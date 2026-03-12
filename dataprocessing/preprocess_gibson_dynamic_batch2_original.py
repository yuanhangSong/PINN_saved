# t0时刻随机采样点 t1-t3时刻沿用 只做平均化 未引入权重
# 版本更新v4：修复平均化逻辑，实现基于基准采样点的速度平均
# 修复内容：对sampled_points只采样一次作为基准，然后用该基准点对四个时刻的环境计算速度，最后只对速度进行平均。
# 新增功能：修改speed_sampling_gpu逻辑，允许传入固定的采样点进行速度计算。
# 修复bug：之前对不相关的随机采样点求平均导致的数据无意义问题。

import sys
sys.path.append('.')

from dataprocessing.convert_to_scaled_off import to_off
# 导入原始的speed_sampling_gpu模块，但我们会重构其使用方式
from dataprocessing.speed_sampling_gpu import point_rand_sample_bound_points, arm_rand_sample_bound_points, point_obstacle_distance, arm_obstacle_distance
import dataprocessing.voxelized_pointcloud_sampling as voxelized_pointcloud_sampling
from glob import glob
import configs.config_loader as cfg_loader
import multiprocessing as mp
from multiprocessing import Pool
import numpy as np
import os
import torch
import igl
import shutil

# --- 全局配置 ---
cfg = cfg_loader.get_config()
print(f"实验名称: {cfg.exp_name}")
print(f"数据目录: {cfg.data_dir}")
print(f"采样数量: {cfg.num_samples}")
print(f"维度: {cfg.num_dim}")

# --- 核心逻辑修改：分离速度计算 ---

def calculate_speed_from_points(sampled_points, v_obs, f_obs, offset, margin, dim):
    """
    使用预先生成的采样点来计算速度场。
    这是对原始 speed_sampling_gpu.py 逻辑的重构。
    """
    numsamples = sampled_points.shape[0]
    
    # 将输入转换为torch tensor
    x0 = torch.tensor(sampled_points[:, :dim], dtype=torch.float32, device='cuda')
    x1 = torch.tensor(sampled_points[:, dim:], dtype=torch.float32, device='cuda')
    
    v_obs_torch = torch.tensor(v_obs, dtype=torch.float32, device='cuda')
    f_obs_torch = torch.tensor(f_obs, dtype=torch.long, device='cuda')
    triangles_obs = v_obs_torch[f_obs_torch].unsqueeze(dim=0)

    # 计算距离
    # 注意：这里假设是点云环境，如果是机械臂环境需要调用 arm_obstacle_distance
    distance0 = point_obstacle_distance(x0, triangles_obs)
    distance1 = point_obstacle_distance(x1, triangles_obs)
    
    distance0_np = distance0.detach().cpu().numpy()
    distance1_np = distance1.detach().cpu().numpy()
    
    # 计算速度
    speed = np.zeros((numsamples, 2))
    speed[:, 0] = np.clip(distance0_np, a_min=offset, a_max=margin) / margin
    speed[:, 1] = np.clip(distance1_np, a_min=offset, a_max=margin) / margin
    
    return speed

# --- 主流程 ---

print('开始查找需要预处理的原始文件...')
base_dir = f"./{cfg.data_dir}"
# 按文件夹分组
folders_to_process = {}
for folder_id in [0, 1]:
    folder_path = os.path.join(base_dir, str(folder_id))
    if os.path.exists(folder_path):
        obj_paths = []
        for time_step in [0, 1, 2, 3]:
            obj_file = os.path.join(folder_path, f"mesh_t{time_step}.obj")
            if os.path.exists(obj_file):
                obj_paths.append(obj_file)
        if obj_paths:
            folders_to_process[folder_path] = sorted(obj_paths)

if not folders_to_process:
    print("❌ 错误: 没有找到任何需要处理的obj文件!")
    sys.exit(1)

# 步骤1: 缩放转换 (obj -> off)
print('\n' + '='*50)
print('步骤1: 开始缩放转换 (obj -> off)')
print('='*50)
all_paths = [path for paths in folders_to_process.values() for path in paths]
if cfg.num_cpus == -1:
    num_cpus = mp.cpu_count()
else:
    num_cpus = cfg.num_cpus

with Pool(num_cpus) as p:
    p.map(to_off, all_paths)
print('✅ 缩放转换完成!')


# 步骤2 & 3: 基准点采样 和 分时速度计算与平均
print('\n' + '='*50)
print('步骤2 & 3: 基准采样与速度平均化')
print('='*50)

for folder, obj_paths in folders_to_process.items():
    print(f"\n处理文件夹: {folder}")
    
    # --- 步骤 2a: 生成基准采样点 ---
    base_obj_path = obj_paths[0] # 使用 t0 作为基准环境
    base_off_path = base_obj_path.replace('.obj', '_scaled.off')
    sampled_points_file = os.path.join(folder, 'sampled_points.npy')
    b_file = os.path.join(folder, 'B.npy')
    
    print(f"  采样基准点 (基于 {os.path.basename(base_obj_path)})...")
    v, f = igl.read_triangle_mesh(base_off_path)
    
    # 设置边距和偏移
    limit = 0.5
    margin = limit / 5.0
    offset = margin / 10.0
    
    # 调用原始函数生成一次性的基准点
    # 注意：这里假设是点云环境，如果是机械臂需要调用 arm_rand_sample_bound_points
    base_sampled_points, _ = point_rand_sample_bound_points(cfg.num_samples, cfg.num_dim, v, f, offset, margin)
    
    # 保存基准点和B矩阵
    np.save(sampled_points_file, base_sampled_points)
    # B矩阵是随机的，这里我们也只生成一次
    B = 0.5 * np.random.normal(0, 1, size=(3, 128))
    np.save(b_file, B)
    print(f"  ✅ 基准点已保存: {sampled_points_file}")
    print(f"  ✅ B矩阵已保存: {b_file}")

    # --- 步骤 2b: 为每个时刻计算速度 ---
    speed_list = []
    for i, path in enumerate(obj_paths):
        print(f"    计算时刻 {i} 的速度 (基于 {os.path.basename(path)})...")
        off_path = path.replace('.obj', '_scaled.off')
        v_t, f_t = igl.read_triangle_mesh(off_path)
        
        # 使用基准点和当前时刻的环境计算速度
        speed_ti = calculate_speed_from_points(base_sampled_points, v_t, f_t, offset, margin, cfg.num_dim)
        speed_list.append(speed_ti)
        
        # (可选) 保存每个时刻独立的速度文件用于调试
        np.save(os.path.join(folder, f'speed_t{i}.npy'), speed_ti)

    # --- 步骤 3: 平均速度 ---
    if speed_list:
        print("  平均化四个时刻的速度...")
        avg_speed = np.mean(speed_list, axis=0)
        avg_speed_file = os.path.join(folder, 'speed.npy')
        np.save(avg_speed_file, avg_speed)
        print(f"  ✅ 平均速度已保存: {avg_speed_file}")

# 步骤4: 体素化点云采样
print('\n' + '='*50)
print('步骤4: 开始体素化点云采样')
print('='*50)
voxelized_pointcloud_sampling.init(cfg)
with Pool(num_cpus) as p:
    p.map(voxelized_pointcloud_sampling.voxelized_pointcloud_sampling, all_paths)
print('✅ 体素化点云采样完成!')


print('\n' + '='*60)
print('🎉 所有预处理步骤完成!')
print('='*60)
print(f"💡 说明: 每个文件夹现在包含:")
print(f"   - 一份基准采样点文件 (sampled_points.npy)")
print(f"   - 一份四个时刻的平均速度文件 (speed.npy)")
print(f"   - (可选的) 各时刻独立的速度文件 (speed_t0.npy 等)")
print(f"\n🚀 现在可以使用这些数据进行训练了!")
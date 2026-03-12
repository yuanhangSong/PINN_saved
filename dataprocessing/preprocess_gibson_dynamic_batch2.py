# 8.29继续改进 引入后面时刻权重更大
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

    # ==============================================================================
    # 以下是需要移动到循环内部的融合逻辑代码块 (开始)
    # ==============================================================================
    
    # --- 开始最终的、兼顾平滑与对比度的时序融合 ---
    # 打印日志，清晰地说明当前正在执行的融合策略。
    print("  对四个时刻的速度进行'基于成本的加权平均 + 对比度增强'...")

    # --- 步骤1: 将速度转化为成本 ---

    # 定义每个时刻的权重，t0到t3的权重按照[1, 2, 3, 4]的比例依次增大。
    # 这体现了“越靠后的时刻越重要”的核心思想。
    weights = np.array([1.0, 2.0, 3.0, 4.0])

    # 将存储在Python列表中的四个Numpy数组（每个形状为[500000, 2]）
    # 沿着一个新的维度（axis=0）堆叠起来，形成一个更大的数组，形状为[4, 500000, 2]。
    # 这样便于后续进行高效的向量化计算。
    stacked_speeds = np.stack(speed_list, axis=0)

    # 核心逻辑：将“速度”(Speed) 转化为“成本”(Cost)。
    # Speed越高（可通行性越好），Cost越低（障碍程度越低）。
    # 这是一个关键步骤，因为它使得“权重越高越重要”和“成本越高越重要”的逻辑保持一致。
    cost = 1.0 - stacked_speeds

    # --- 步骤2: 对成本进行加权平均 ---

    # 为了使用Numpy的广播(broadcasting)功能进行高效计算，
    # 我们需要将一维的权重数组[4,]变形为[4, 1, 1]。
    # 这样在计算时，每个时刻的权重[w]会被自动扩展，去乘以对应时刻的整个成本场[500000, 2]。
    weights_reshaped = weights.reshape(-1, 1, 1)

    # 调用Numpy的average函数，沿着时刻维度(axis=0)对成本进行加权平均。
    # np.average会自动处理权重的归一化（即除以权重的总和10）。
    # 得到的avg_cost是一个[500000, 2]的数组，其中每个值都蕴含了时序加权信息。
    avg_cost = np.average(cost, axis=0, weights=weights)

    # --- 步骤3: 将平均成本转化回平均速度 ---

    # 将计算出的“平均成本”重新转化回模型需要的“平均速度”格式。
    # 此时得到的avg_speed是一个平滑的、且物理上合理的融合速度场。
    avg_speed = 1.0 - avg_cost
    print("  基于成本的加权平均计算完成。")

    # --- 步骤4: 对平滑的平均结果进行二次方对比度增强 ---

    # 对上一步得到的平滑速度场进行非线性变换（平方）。
    # 这个操作可以不成比例地拉低中低速区的值，从而在不破坏整体平滑性的前提下，
    # 显著增强障碍物“阴影”与开阔空间的对比度，让轮廓在训练时更容易被学习。
    final_speed = np.power(avg_speed, 2)
    print("  已对最终结果进行二次方对比度增强。")

    # 定义最终保存融合后speed.npy文件的路径。
    avg_speed_file = os.path.join(folder, 'speed.npy')
    # 将最终处理好的Numpy数组保存到磁盘。
    np.save(avg_speed_file, final_speed)

    print("  最终融合速度已保存！")
    # --- 时序融合结束 ---
    
    # ==============================================================================
    # 融合逻辑代码块 (结束)
    # ==============================================================================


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
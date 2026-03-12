# compare_plans_debug.py
# 用于调试 Gibson 环境下的路径规划，重点监控 Tau 值的变化以排查穿墙问题

import os
# 1. 必须最先设置环境变量，解决某些环境下的 OpenMP 冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# 2. 紧接着导入 Open3D
import open3d as o3d

# 3. 导入其他必要库
import sys
import torch
import numpy as np
import igl
from timeit import default_timer as timer

# 将当前目录加入系统路径，确保能找到 models 文件夹
sys.path.append('.')
# 确保你目录下有 models/model_res_sigmoid_multi.py
from models import model_res_sigmoid_multi as md

def run_comparison():
    print("--- 启动轨迹对比与深度调试程序 ---")
    
    # 设置运行设备，根据你的实际情况选择 'cuda' 或 'cpu'
    # 如果是在本地 Mac 上调试，通常用 'cpu'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"当前运行设备: {device}")

    # --- 配置区域 ---
    # 请根据实际情况修改文件路径
    mesh_path = "./data/gibson/mesh_z_up_scaled.off"   # 障碍物网格路径
    b_matrix_path = "./data/gibson/B.txt"             # 环境编码矩阵路径
    
    # 模型权重路径 (替换为你实际训练出的 .pt 文件路径)
    # 建议先只填一个你觉得有问题的模型进行单模型调试
    original_model_pt = "./Experiments/Gibson/Model_Epoch_01500.pt" 
    
    # 测试起点和终点 [sx, sy, sz, gx, gy, gz]
    # 注意：这些坐标应该是归一化后的坐标 (通常在 -1 到 1 之间，或者是你训练时的尺度)
    # 如果你的训练数据除以了 20，这里也要填除以 20 后的值
    # 下面这个坐标是示例，请换成你发现穿墙的具体坐标
    start_goal_pair = np.array([[-0.3, -0.35, -0.3, 0.1, 0.35, -0.125]]) 
    
    env_id = 0 # 对应 B.txt 中的第几行环境编码
    # ----------------

    # 4. 加载环境编码 B 矩阵
    print(f"正在加载环境编码: {b_matrix_path}")
    if os.path.exists(b_matrix_path):
        B = np.loadtxt(b_matrix_path)
        B = torch.from_numpy(B).float().to(device)
    else:
        print(f"错误: 找不到文件 {b_matrix_path}")
        return

    # 5. 加载模型
    # 初始化模型结构 (参数 dim=3 表示 xyz 三维空间, B=LatentCode维度)
    # 注意：B.shape[1] 必须与训练时的 latent code 维度一致
    model_debug = md.Model(None, None, 3, B.shape[1], device=device)
    
    print(f"正在加载模型权重: {original_model_pt}")
    if os.path.exists(original_model_pt):
        checkpoint = torch.load(original_model_pt, map_location=device)
        # 处理可能存在的 'module.' 前缀 (如果是多卡训练保存的)
        state_dict = checkpoint['model_state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        model_debug.network.load_state_dict(new_state_dict)
        model_debug.network.eval() # 设置为评估模式
    else:
        print(f"错误: 找不到模型文件 {original_model_pt}")
        return

    # 6. 生成并调试轨迹
    print("\n开始计算轨迹并监控 Tau 值...")
    
    # 提取对应环境的 Latent Code
    # reshape 为 [1, latent_dim] 以便广播
    B_mat = B[env_id].unsqueeze(0) 

    traj_points, debug_logs = get_trajectory_with_debug(model_debug, start_goal_pair, B_mat, device)

    # 7. 可视化
    print("正在准备可视化窗口...")
    
    # 加载障碍物 Mesh
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.7, 0.7, 0.7]) # 灰色墙壁

    # 创建轨迹点云
    pcd_traj = o3d.geometry.PointCloud()
    pcd_traj.points = o3d.utility.Vector3dVector(traj_points)
    
    # 根据 Tau 值给轨迹上色 (热力图效果)
    # Tau 越大(接近1)越红，Tau 越小(难走)越蓝
    # 这里简单处理：红色(1,0,0)表示畅通，蓝色(0,0,1)表示拥堵
    colors = []
    for log in debug_logs:
        tau = log['tau']
        # 简单的颜色映射: tau=0 -> 蓝, tau=1 -> 红
        c = [tau, 0, 1 - tau] 
        # 截断颜色值在 0-1 之间
        c = [max(0, min(1, x)) for x in c]
        colors.append(c)
    # 因为 debug_logs 可能比 traj_points 少一个(如果最后一个点没记录)，对齐一下
    if len(colors) < len(traj_points):
        colors.append(colors[-1])
    
    pcd_traj.colors = o3d.utility.Vector3dVector(np.array(colors))

    # 创建起点和终点球体
    start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.05)
    start_sphere.translate(traj_points[0])
    start_sphere.paint_uniform_color([0, 1, 0]) # 绿色起点

    end_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.05)
    end_sphere.translate(traj_points[-1])
    end_sphere.paint_uniform_color([0, 0, 1]) # 蓝色终点

    # 显示
    o3d.visualization.draw_geometries([mesh, pcd_traj, start_sphere, end_sphere], 
                                      window_name="Gibson Trajectory Debug (Red=High Tau, Blue=Low Tau)")


def get_trajectory_with_debug(model, points, B_mat, device):
    """
    生成轨迹并实时打印调试信息
    """
    # 转换输入数据
    XP = torch.from_numpy(points).float().to(device)
    XP.requires_grad = True # 必须开启梯度，因为要计算对输入的梯度
    
    path_list = [XP[:, 0:3].detach().cpu().numpy()] # 保存路径点 [sx, sy, sz]
    debug_logs = []
    
    # 记录初始状态
    tau_init, _ = model.network.out(XP, B_mat)
    print(f"初始状态: Tau = {tau_init.item():.4f}")

    # 规划参数
    max_steps = 1500
    step_size = 0.03 # 步长 (如果穿墙，尝试改为 0.005)
    stop_threshold = 0.1 # 到达终点的距离阈值

    for i in range(max_steps):
        # 1. 获取 Tau
        # model.network.out 返回 (tau, coords)
        tau_pred, _ = model.network.out(XP, B_mat)
        tau_val = tau_pred.item()
        
        # 2. 计算当前位置到目标的直线距离
        # points 结构: [batch, 6] -> [sx, sy, sz, gx, gy, gz]
        # 前3位是当前位置，后3位是目标位置
        curr_pos = XP[:, 0:3]
        goal_pos = XP[:, 3:6]
        dist = torch.norm(curr_pos - goal_pos)
        
        # 3. 记录日志
        current_pos_np = curr_pos.detach().cpu().numpy()[0]
        debug_logs.append({
            "step": i,
            "pos": current_pos_np,
            "tau": tau_val,
            "dist": dist.item()
        })
        
        # 4. 关键调试打印 (每 20 步打印一次，或者当 Tau 突然变大时打印)
        if i % 20 == 0:
            print(f"[Step {i:04d}] Pos: ({current_pos_np[0]:.2f}, {current_pos_np[1]:.2f}, {current_pos_np[2]:.2f}) "
                  f"| Tau: {tau_val:.4f} | Dist: {dist.item():.2f}")

        # 5. 计算梯度并更新位置
        # Gradient 函数内部会进行反向传播计算 d(Tau)/d(Input)
        gradient = model.Gradient(XP.clone(), B_mat)
        
        # 梯度下降更新: x_new = x_old - step * gradient
        # 注意: 只需要更新前3维 (当前位置)，后3维 (目标位置) 保持不变
        # 但 model.Gradient 通常返回的是对整个 6 维输入的梯度
        # 此时只需要取前 3 维的梯度来更新位置
        # (假设 Gradient 实现已经处理好了方向，通常是朝着目标走)
        
        # P-NTFields 的 Gradient 返回通常是归一化后的方向向量
        XP = XP + step_size * gradient 
        
        # 6. 保存新位置
        path_list.append(XP[:, 0:3].detach().cpu().numpy())
        
        # 7. 终止条件
        if dist < stop_threshold:
            print(f"SUCCESS: 到达终点，耗时 {i} 步。")
            break
            
    # 将路径列表转换为 (N, 3) 的 numpy 数组
    # 注意 path_list 中的元素本身是 (1, 3) 的 numpy 数组
    path_array = np.concatenate(path_list, axis=0)
    
    # 如果此时需要恢复尺度 (例如训练时数据除以了20)
    # path_array = path_array * 20.0 
    
    return path_array, debug_logs

if __name__ == "__main__":
    run_comparison()
# -*- coding: utf-8 -*-
import os
import numpy as np
import open3d as o3d
import glob

# ---------------- 配置区域 ----------------
# 指向包含 sampled_points.npy 的文件夹
# 如果有子文件夹 (如 datasets/gibson/0/), 请修改这里
DATASET_PATH = "./datasets/gibson/0/" 
# ----------------------------------------

def inspect_npy():
    print(f"--- 正在检查数据集路径: {DATASET_PATH} ---")
    
    # 1. 自动搜索 .npy 文件
    # 优先找当前目录下，如果没有，找子目录下
    points_path = os.path.join(DATASET_PATH, "sampled_points.npy")
    speed_path = os.path.join(DATASET_PATH, "speed.npy")
    
    # 如果找不到，尝试去子文件夹搜一个出来
    if not os.path.exists(points_path):
        search_pts = glob.glob(os.path.join(DATASET_PATH, "*/sampled_points.npy"))
        if len(search_pts) > 0:
            points_path = search_pts[0]
            # 假设 speed 在同一目录下
            speed_path = points_path.replace("sampled_points.npy", "speed.npy")
            print(f"在子目录找到数据: {os.path.dirname(points_path)}")
        else:
            print(f"错误: 在 {DATASET_PATH} 下找不到 sampled_points.npy")
            return

    print(f"正在读取: {points_path}")
    print(f"正在读取: {speed_path}")

    try:
        # 2. 加载数据
        points = np.load(points_path)
        speed = np.load(speed_path)
        
        # P-NTFields 的 points 通常是 (N, 2*dim)，包含 start 和 goal
        # speed 通常是 (N, 2) 或 (N, 1)，对应 start/goal 处的速度
        
        print(f"\n数据形状:")
        print(f"  - Points: {points.shape}") 
        print(f"  - Speed:  {speed.shape}")

        # 3. 核心诊断：速度分布
        # Speed = 1.0 (或接近 1) -> 自由空间
        # Speed < 1.0 (越小越堵) -> 障碍物
        
        # 展平以便统计
        speed_flat = speed.flatten()
        min_s = speed_flat.min()
        max_s = speed_flat.max()
        avg_s = speed_flat.mean()
        
        print(f"\n>>> 速度标签统计 (真相时刻) <<<")
        print(f"  - 最小速度 (Min): {min_s:.4f}")
        print(f"  - 最大速度 (Max): {max_s:.4f}")
        print(f"  - 平均速度 (Avg): {avg_s:.4f}")
        
        # 4. 判定结论
        threshold = 0.95
        obstacle_mask = speed_flat < threshold
        obs_count = np.sum(obstacle_mask)
        total_count = len(speed_flat)
        ratio = obs_count / total_count * 100

        if obs_count == 0:
            print("\n【结论】：💥 数据生成严重错误！")
            print("  所有点的速度都 > 0.95。")
            print("  原因：preprocess.py 生成数据时，坐标缩放没对上，采样点全落在了空地上。")
            print("  难怪模型学不到障碍，因为教科书里全是白纸！")
        else:
            print(f"\n【结论】：数据包含障碍物信息。")
            print(f"  发现 {obs_count} 个障碍点 (占比 {ratio:.2f}%)。")
            print("  如果模型依然穿墙，那说明是训练过程 (Loss/Alpha) 的问题。")

        # 5. 可视化 (仅显示障碍物点)
        if obs_count > 0:
            print(f"\n正在可视化障碍物点 (前 5000 个)...")
            # points 是 [N, 2*dim]，我们取前 dim 维作为 start 位置
            dim = points.shape[1] // 2
            
            # 找出是障碍物的索引
            # 注意 speed 可能对应 start 和 goal，这里简单起见，假设 speed 和 points 行对应
            # 如果 speed 是 (N, 2)，flatten 后索引会乱，我们只看第一列 (start speed)
            if speed.ndim > 1 and speed.shape[1] >= 1:
                mask = speed[:, 0] < threshold
                obs_points = points[mask, :3] # 取前3维 (x,y,z)
            else:
                mask = speed < threshold
                obs_points = points[mask, :3]

            # 降采样以免卡顿
            if len(obs_points) > 5000:
                indices = np.random.choice(len(obs_points), 5000, replace=False)
                obs_points = obs_points[indices]

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(obs_points)
            pcd.paint_uniform_color([0, 0, 1]) # 蓝色
            
            # 尝试加载 Mesh 做参照
            mesh_file = os.path.join(os.path.dirname(points_path), "mesh_z_up_scaled.off")
            geometries = [pcd]
            
            if os.path.exists(mesh_file):
                print(f"  加载参照 Mesh: {mesh_file}")
                mesh = o3d.io.read_triangle_mesh(mesh_file)
                mesh.compute_vertex_normals()
                mesh.paint_uniform_color([0.7, 0.7, 0.7])
                geometries.append(mesh)
            
            print("可视化窗口说明：蓝色点=数据中标记为障碍的位置")
            o3d.visualization.draw_geometries(geometries, window_name="NPY Data Inspector")

    except Exception as e:
        print(f"读取失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    inspect_npy()
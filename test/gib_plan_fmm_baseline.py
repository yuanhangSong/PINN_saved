# 文件: test/gib_plan_fmm_baseline.py (最终修正版)

import time
import numpy as np
import trimesh
import skfmm
from scipy.ndimage import distance_transform_edt
import open3d as o3d

# --- 辅助函数 (已修正) ---

def world_to_grid(world_coords, origin, voxel_size, grid_shape):
    """将世界坐标转换为网格索引。"""
    grid_coords = ((np.array(world_coords) - origin) / voxel_size).astype(int)
    # 避免索引越界
    return tuple(np.clip(grid_coords, 0, np.array(grid_shape) - 1))

def grid_to_world(grid_indices, origin, voxel_size):
    """将网格索引转换为世界坐标。"""
    return np.array(grid_indices) * voxel_size + origin

# --- 主规划函数 (已修正) ---

def plan_fmm_once(scene_mesh, start_point, goal_point, voxel_size=0.2, path_step_size=0.5):
    """
    使用FMM算法进行一次路径规划。
    """
    start_time = time.time()
    
    try:
        # === 阶段一: 环境预处理 ===
        voxel_grid = scene_mesh.voxelized(pitch=voxel_size)
        obstacle_grid = voxel_grid.matrix
        origin = voxel_grid.transform[:3, 3]
        grid_shape = obstacle_grid.shape

        free_space_grid = ~obstacle_grid
        distance_field = distance_transform_edt(free_space_grid) # dx/sampling is handled later

        safety_margin_voxels = 2
        speed_grid = np.clip(distance_field / safety_margin_voxels, 0, 1)
        speed_grid[obstacle_grid] = 1e-6

        # === 阶段二: FMM核心计算 ===
        phi = np.ones_like(obstacle_grid, dtype=np.float64)
        goal_idx = world_to_grid(goal_point, origin, voxel_size, grid_shape)
        
        if obstacle_grid[goal_idx]:
            print("警告: FMM目标点位于障碍物内！")
            return None, time.time() - start_time, False
            
        phi[goal_idx] = -1.0
        
        travel_time_field = skfmm.travel_time(phi, speed=speed_grid, dx=voxel_size)
        
        # === 阶段三: 路径提取 ===
        start_idx = world_to_grid(start_point, origin, voxel_size, grid_shape)
        
        if obstacle_grid[start_idx]:
            print("警告: FMM起始点位于障碍物内！")
            return None, time.time() - start_time, False

        current_idx = np.array(start_idx)
        path_indices = [current_idx]
        
        max_path_points = int(np.linalg.norm(np.array(goal_point) - np.array(start_point)) / path_step_size * 5)

        for _ in range(max_path_points):
            if np.linalg.norm(current_idx - goal_idx) < 1.5: # 足够接近目标
                break
            
            # 计算梯度
            grad = np.array(np.gradient(travel_time_field))
            current_grad = np.array([grad[i][tuple(current_idx.astype(int))] for i in range(3)])
            
            if np.linalg.norm(current_grad) < 1e-6:
                break
            
            step_direction = -current_grad / np.linalg.norm(current_grad)
            
            # 使用 path_step_size 移动
            next_idx_float = current_idx + step_direction * (path_step_size / voxel_size)
            next_idx = np.round(next_idx_float).astype(int)
            
            if np.array_equal(next_idx, current_idx):
                break
                
            current_idx = next_idx
            path_indices.append(current_idx)

        path_indices.append(np.array(goal_idx))

        path = np.array([grid_to_world(idx, origin, voxel_size) for idx in path_indices])
        
        path[0] = np.array(start_point)
        path[-1] = np.array(goal_point)

        planning_time = time.time() - start_time
        return path, planning_time, True

    except Exception as e:
        import traceback
        print(f"FMM规划过程中出现错误: {e}")
        traceback.print_exc()
        planning_time = time.time() - start_time
        return None, planning_time, False


# ==========================================================
# --- 以下是用于独立测试本文件的代码块 (可视化效果已优化) ---
# ==========================================================

def create_path_visual(path, color, radius=0.08):
    """根据路径点创建一个由圆柱体和球体关节组成的、无断点的加粗轨迹"""
    if path is None or len(path) < 2:
        return []
    geometries = []
    for i in range(len(path) - 1):
        p_start, p_end = path[i], path[i+1]
        direction = p_end - p_start
        length = np.linalg.norm(direction)
        if length < 1e-6: continue
        direction /= length
        z_axis = np.array([0, 0, 1])
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length)
        if np.allclose(np.abs(np.dot(z_axis, direction)), 1.0):
             if direction[2] < 0:
                  rotation_matrix = cylinder.get_rotation_matrix_from_xyz((np.pi, 0, 0))
                  cylinder.rotate(rotation_matrix, center=(0, 0, 0))
        else:
            rotation_axis = np.cross(z_axis, direction)
            angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
            rotation_vector = rotation_axis * angle
            rotation_matrix = cylinder.get_rotation_matrix_from_axis_angle(rotation_vector)
            cylinder.rotate(rotation_matrix, center=(0, 0, 0))
        cylinder.translate((p_start + p_end) / 2)
        cylinder.paint_uniform_color(color)
        geometries.append(cylinder)
    for point in path:
        joint_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        joint_sphere.translate(point)
        joint_sphere.paint_uniform_color(color)
        geometries.append(joint_sphere)
    return geometries

if __name__ == '__main__':
    print("--- 正在独立运行 FMM 规划器进行快速测试 (最终修正版) ---")

    # 1. 加载测试环境
    print("正在加载测试环境...")
    mesh_filepath = "datasets/sim/0/mesh_z_up_scaled.off" 
    scene_mesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh.apply_scale(20)
    print("环境加载完成。")

    # 2. 定义一个测试任务
    start_point_test = (-4, -7, -2)
    goal_point_test = (6, 7, 7)
    print(f"测试任务: 从 {start_point_test} 到 {goal_point_test}")

    # 3. 调用规划函数
    path, planning_time, success = plan_fmm_once(
        scene_mesh,
        start_point_test,
        goal_point_test,
        voxel_size=0.15,
        path_step_size=0.3
    )

    # 4. 打印并可视化结果
    if success:
        print(f"\n规划成功！")
        print(f"  - 耗时: {planning_time:.4f} 秒")
        print(f"  - 路径长度: {np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)):.4f}")
        print(f"  - 路径包含 {len(path)} 个点")

        print("正在准备可视化...")
        
        scene_o3d = o3d.io.read_triangle_mesh(mesh_filepath)
        scene_o3d.scale(20, center=(0,0,0))
        scene_o3d.compute_vertex_normals()
        
        fmm_color = [242/255, 125/255, 12/255]
        path_geometries = create_path_visual(path, fmm_color, radius=0.08)
            
        start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2).translate(start_point_test).paint_uniform_color([0.2, 0.2, 0.2])
        goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2).translate(goal_point_test).paint_uniform_color([0.9, 0.9, 0.1])

        geometries_to_draw = [scene_o3d, start_sphere, goal_sphere] + path_geometries

        print("正在打开可视化窗口...")
        o3d.visualization.draw_geometries(geometries_to_draw, window_name="FMM 独立测试", width=1600, height=900)

    else:
        print(f"\n规划失败。耗时: {planning_time:.4f} 秒")
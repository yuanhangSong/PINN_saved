# 文件: test/gib_plan_apf_baseline.py (已更新为Grid-Based APF)
# 描述: 实现了两种APF规划器：
#       1. plan_apf_once (在线查询式，速度快)
#       2. plan_apf_grid_once (基于网格的场计算，速度慢，更符合理论)

import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

import numpy as np
import trimesh
from timeit import default_timer as timer
import open3d as o3d
from scipy.interpolate import RegularGridInterpolator

# =================================================================
# --- APF 核心功能函数 (在线查询版本，保留备用) ---
# =================================================================

def calculate_attractive_force(current_pos, goal_pos, k_att=1.0):
    return k_att * (goal_pos - current_pos)

def calculate_repulsive_force(current_pos, mesh_obstacle, k_rep=1.0, influence_radius=2.0):
    closest_points, distances, _ = trimesh.proximity.closest_point(mesh_obstacle, [current_pos])
    dist_to_obs = distances[0]
    if dist_to_obs > influence_radius or dist_to_obs < 1e-6:
        return np.zeros_like(current_pos)
    closest_point_on_obs = closest_points[0]
    rep_direction = (current_pos - closest_point_on_obs) / dist_to_obs
    rep_magnitude = k_rep * ((1.0 / dist_to_obs) - (1.0 / influence_radius)) * (1.0 / dist_to_obs**2)
    return rep_magnitude * rep_direction

def plan_apf_once(mesh_obstacle, x_init, x_goal, **kwargs):
    """在线查询式APF：速度快，不预计算场。"""
    start_time = timer()
    # ... (原有 plan_apf_once 的代码保持不变) ...
    step_size = kwargs.get('step_size', 0.2)
    max_iter = kwargs.get('max_iter', 1000)
    goal_threshold = kwargs.get('goal_threshold', 0.3)
    local_minima_threshold = kwargs.get('local_minima_threshold', 1e-6)
    local_minima_patience = kwargs.get('local_minima_patience', 15)
    k_att = kwargs.get('k_att', 1.0)
    k_rep = kwargs.get('k_rep', 2.0)
    influence_radius = kwargs.get('influence_radius', 3.0)
    current_pos = np.array(x_init, dtype=float)
    goal_pos = np.array(x_goal, dtype=float)
    path = [current_pos]
    stuck_counter = 0
    for i in range(max_iter):
        dist_to_goal = np.linalg.norm(current_pos - goal_pos)
        if dist_to_goal <= goal_threshold:
            path.append(goal_pos)
            end_time = timer()
            return np.array(path), end_time - start_time
        f_att = calculate_attractive_force(current_pos, goal_pos, k_att)
        f_rep = calculate_repulsive_force(current_pos, mesh_obstacle, k_rep, influence_radius)
        total_force = f_att + f_rep
        if np.linalg.norm(total_force) < 1e-6:
             end_time = timer()
             return np.array(path), end_time - start_time
        direction = total_force / np.linalg.norm(total_force)
        next_pos = current_pos + step_size * direction
        if np.linalg.norm(next_pos - current_pos) < local_minima_threshold:
            stuck_counter += 1
            if stuck_counter >= local_minima_patience:
                print("规划失败: 陷入局部最优。")
                break
        else:
            stuck_counter = 0
        current_pos = next_pos
        path.append(current_pos)
    end_time = timer()
    print(f"规划失败: 超过最大迭代次数 ({max_iter})。")
    return np.array(path), end_time - start_time


# =================================================================
# --- [核心修改] 基于Grid的场计算APF ---
# =================================================================

def plan_apf_grid_once(mesh_obstacle, x_init, x_goal, **kwargs):
    """
    基于Grid的APF：先计算全局势场，再进行路径规划。
    计时包含场计算和路径提取两个阶段。
    """
    # --- 计时开始 ---
    start_time = timer()

    # --- APF 参数 ---
    voxel_size = kwargs.get('voxel_size', 0.3)
    padding = kwargs.get('padding', 2.0)
    k_att = kwargs.get('k_att', 1.0)
    k_rep = kwargs.get('k_rep', 50.0) # 增大斥力系数以在场中产生更强效果
    influence_radius = kwargs.get('influence_radius', 4.0)
    max_iter = kwargs.get('max_iter', 2000)
    step_size = kwargs.get('step_size', voxel_size * 0.5)
    goal_threshold = kwargs.get('goal_threshold', voxel_size)
    
    # --- 阶段一: 构建势场 ---
    print("  APF(Grid): 正在构建势场...")
    
    # 1. 确定网格边界和尺寸
    bounds = mesh_obstacle.bounds
    min_bound = np.min(np.vstack([bounds[0], x_init, x_goal]), axis=0) - padding
    max_bound = np.max(np.vstack([bounds[1], x_init, x_goal]), axis=0) + padding
    
    grid_dims = np.ceil((max_bound - min_bound) / voxel_size).astype(int)
    x_coords = np.linspace(min_bound[0], max_bound[0], grid_dims[0])
    y_coords = np.linspace(min_bound[1], max_bound[1], grid_dims[1])
    z_coords = np.linspace(min_bound[2], max_bound[2], grid_dims[2])
    
    grid_x, grid_y, grid_z = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
    all_grid_points = np.vstack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()]).T

    # 2. 计算引力势场 U_att = 0.5 * k_att * dist_to_goal^2
    goal_pos = np.array(x_goal)
    dist_to_goal_sq = np.sum((all_grid_points - goal_pos)**2, axis=1)
    attractive_field = 0.5 * k_att * dist_to_goal_sq
    attractive_field = attractive_field.reshape(grid_dims)

    # 3. 计算斥力势场 U_rep
    _, distances, _ = trimesh.proximity.closest_point(mesh_obstacle, all_grid_points)
    repulsive_field = np.zeros_like(distances)
    mask = (distances < influence_radius) & (distances > 1e-6)
    repulsive_field[mask] = 0.5 * k_rep * ((1.0 / distances[mask]) - (1.0 / influence_radius))**2
    repulsive_field = repulsive_field.reshape(grid_dims)
    
    # 4. 合成总势场
    total_field = attractive_field + repulsive_field
    
    field_build_time = timer()
    print(f"  APF(Grid): 势场构建完成, 耗时: {field_build_time - start_time:.4f} 秒")

    # --- 阶段二: 路径提取 ---
    # 1. 计算势场的梯度
    grad_x, grad_y, grad_z = np.gradient(-total_field, voxel_size, voxel_size, voxel_size)

    # 2. 创建梯度插值器
    interp_grad_x = RegularGridInterpolator((x_coords, y_coords, z_coords), grad_x)
    interp_grad_y = RegularGridInterpolator((x_coords, y_coords, z_coords), grad_y)
    interp_grad_z = RegularGridInterpolator((x_coords, y_coords, z_coords), grad_z)

    # 3. 梯度下降
    current_pos = np.array(x_init, dtype=float)
    path = [current_pos]
    for _ in range(max_iter):
        if np.linalg.norm(current_pos - goal_pos) < goal_threshold:
            path.append(goal_pos)
            break
        
        # 检查是否越界
        if np.any(current_pos < min_bound) or np.any(current_pos > max_bound):
            print("规划失败: 路径超出网格边界。")
            break
            
        # 插值获取当前点的梯度
        grad_vec = np.array([interp_grad_x(current_pos)[0], 
                               interp_grad_y(current_pos)[0], 
                               interp_grad_z(current_pos)[0]])
        
        norm = np.linalg.norm(grad_vec)
        if norm < 1e-9:
            print("规划失败: 梯度为零, 陷入局部最优。")
            break
        
        direction = grad_vec / norm
        current_pos = current_pos + step_size * direction
        path.append(current_pos)
        
    # --- 计时结束 ---
    end_time = timer()
    planning_time = end_time - start_time
    
    return np.array(path), planning_time


# =================================================================
# --- 用于单次规划与可视化的主函数块 ---
# =================================================================
if __name__ == '__main__':
    print("--- 单次 Grid-Based APF 规划与可视化测试 ---")
    
    print("正在加载环境...")
    gib_id = 0
    mesh_filepath = f"datasets/c3d02/{gib_id}/mesh_z_up_scaled.off"
    scene_mesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh.apply_scale(20)
    print("环境加载完成。")

    #x_init_test = (-4.5, -1.5, -3)
    #x_goal_test = (7, 7, 2.5)
    x_init_test = (-8, 6, 6)
    x_goal_test = (0, -4, 0)
    print(f"起点: {x_init_test}, 终点: {x_goal_test}")

    # --- 调用新的 Grid-Based APF 规划函数 ---
    path, planning_time = plan_apf_grid_once(
        scene_mesh, 
        x_init_test, 
        x_goal_test,
        voxel_size=0.4 # 可以调整此参数来平衡速度和精度
    )
    
    print(f"总规划用时 (含建场): {planning_time:.4f} 秒")
    
    dist_to_goal = np.linalg.norm(path[-1] - np.array(x_goal_test)) if path is not None and len(path) > 0 else float('inf')
    if path is not None and dist_to_goal < 0.5:
        print(f"已找到路径！路径长度: {len(path)} 点。现在进行可视化...")
    else:
        print("未能找到有效路径。显示当前已探索的路径...")

    # ... (可视化代码保持不变) ...
    o3d_mesh = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(scene_mesh.vertices),
        triangles=o3d.utility.Vector3iVector(scene_mesh.faces)
    )
    o3d_mesh.compute_vertex_normals()
    geometries_to_draw = [o3d_mesh]
    color_start = [30/255, 144/255, 255/255] 
    color_goal = [255/255, 69/255, 0/255]     
    color_path = [173/255, 255/255, 47/255]   
    start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.3).translate(x_init_test).paint_uniform_color(color_start)
    goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.3).translate(x_goal_test).paint_uniform_color(color_goal)
    geometries_to_draw.extend([start_sphere, goal_sphere])
    if path is not None and len(path) > 1:
        # ... (此处省略了加粗轨迹的可视化代码，您可以直接使用之前版本中的 create_path_visual 函数) ...
        #pass # 建议使用create_path_visual函数来获得更好的视觉效果
        # 定义路径的粗细
        path_radius = 0.05 # 您可以调整这个值来改变粗细
        
        # 遍历路径中的所有线段
        for i in range(len(path) - 1):
            p_start = path[i]
            p_end = path[i+1]
            
            # 1. 计算线段的几何属性
            direction = p_end - p_start
            length = np.linalg.norm(direction)
            if length < 1e-6: # 避免创建长度为0的圆柱体
                continue
            direction /= length
            
            # 2. 创建一个标准圆柱体
            # 默认是沿着Z轴创建的，高度为length，半径为path_radius
            cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=path_radius, height=length)
            
            # 3. 计算从Z轴到目标方向的旋转
            z_axis = np.array([0, 0, 1])
            # 旋转轴是Z轴和目标方向的叉积
            rotation_axis = np.cross(z_axis, direction)
            # 旋转角度是Z轴和目标方向的点积的反余弦
            angle = np.arccos(np.dot(z_axis, direction))
            
            # 使用 open3d 的 get_rotation_matrix_from_axis_angle 方法
            # 注意：它需要一个旋转向量（轴 * 角度）
            rotation_vector = rotation_axis * angle
            rotation_matrix = cylinder.get_rotation_matrix_from_axis_angle(rotation_vector)
            
            # 4. 应用旋转和平移
            cylinder.rotate(rotation_matrix, center=(0, 0, 0))
            # 将圆柱体的中心平移到线段的中点
            cylinder.translate((p_start + p_end) / 2)
            
            # 5. 上色并添加到可视化列表
            cylinder.paint_uniform_color(color_path)
            geometries_to_draw.append(cylinder)
    o3d.visualization.draw_geometries(geometries_to_draw, window_name="Grid-Based APF Path Visualization")
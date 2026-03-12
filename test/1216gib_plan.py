# 1216
# 文件: gib_plan.py (P-NTFields 规划器 - 已改进轨迹可视化样式)
# !!!!pntfields
import sys
import os
import torch
import numpy as np
from torch.autograd import Variable
from timeit import default_timer as timer
import open3d as o3d
import trimesh

# --- 路径设置 (无变动) ---
project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from models import model_res_sigmoid_multi as md

def plan_pntfields_once(model, B, x_init, x_goal, max_iter=500, step_size=0.03):
    """
    使用P-NTFields模型执行一次规划任务。 (函数无变动)
    返回: (path, planning_time)
          如果成功，path是numpy数组，planning_time是耗时
          如果失败，path是None，planning_time是耗时
    """
    device = next(model.network.parameters()).device
    start_goal_np = np.array([list(x_init) + list(x_goal)])
    XP = Variable(torch.Tensor(start_goal_np)).to(device)
    XP = XP / 20.0

    dis = torch.norm(XP[:, 3:6] - XP[:, 0:3])
    start_time = timer()
    point0 = [XP[:, 0:3].clone()]
    point1 = [XP[:, 3:6].clone()]
    iter_count = 0
    path_found = False

    while dis > 0.06:
        gradient = model.Gradient(XP.clone(), B)
        XP = XP + step_size * gradient
        dis = torch.norm(XP[:, 3:6] - XP[:, 0:3])
        point0.append(XP[:, 0:3].clone())
        point1.append(XP[:, 3:6].clone())
        iter_count += 1
        if iter_count > max_iter:
            break
    
    end_time = timer()
    planning_time = end_time - start_time

    if dis <= 0.06:
        path_found = True

    if path_found:
        point1.reverse()
        path_tensor = torch.cat(point0 + point1)
        path_np = path_tensor.to('cpu').data.numpy()
        path_np = path_np * 20.0
        return path_np, planning_time
    else:
        return None, planning_time

# --- [新增代码] 从 visualize_all_paths.py 借鉴的轨迹可视化函数 ---
def create_path_visual(path, color, radius=0.06):
    """
    根据路径点创建一个由圆柱体和球体关节组成的、无断点的加粗轨迹。
    这个函数直接从 visualize_all_paths.py 复制而来，用于生成更美观的路径。

    参数:
    - path (np.ndarray): 路径点数组。
    - color (list): 路径的RGB颜色。
    - radius (float): 路径（圆柱/球体）的半径。

    返回:
    - list: 包含所有圆柱和球体几何对象的列表。
    """
    if path is None or len(path) < 2:
        return []
    
    geometries = []
    
    # 1. 创建圆柱体来连接路径中的连续点
    for i in range(len(path) - 1):
        p_start, p_end = path[i], path[i+1]
        direction = p_end - p_start
        length = np.linalg.norm(direction)
        if length < 1e-6: continue # 忽略长度过短的线段
        direction /= length
        
        # 计算从默认的Z轴到目标方向的旋转
        z_axis = np.array([0, 0, 1])
        rotation_axis = np.cross(z_axis, direction)
        angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        
        # 创建一个标准圆柱体
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length)
        
        # 处理方向与Z轴完全平行或反向的特殊情况
        if np.allclose(np.abs(np.dot(z_axis, direction)), 1.0):
             if direction[2] < 0: # 如果方向是 (0,0,-1)
                  rotation_matrix = cylinder.get_rotation_matrix_from_xyz((np.pi, 0, 0))
                  cylinder.rotate(rotation_matrix, center=(0, 0, 0))
        else: # 一般情况下的旋转
            rotation_vector = rotation_axis * angle
            rotation_matrix = cylinder.get_rotation_matrix_from_axis_angle(rotation_vector)
            cylinder.rotate(rotation_matrix, center=(0, 0, 0))
        
        # 将圆柱体移动到两个点的中心位置
        cylinder.translate((p_start + p_end) / 2)
        cylinder.paint_uniform_color(color)
        geometries.append(cylinder)
        
    # 2. 在每个路径点上添加球体作为“关节”，使路径看起来更平滑
    for point in path:
        joint_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        joint_sphere.translate(point)
        joint_sphere.paint_uniform_color(color)
        geometries.append(joint_sphere)
        
    return geometries

# --- 用于单独快速测试的主函数块 (已修改可视化部分) ---
if __name__ == '__main__':
    print("--- 单次 P-NTFields 规划与可视化测试 (改进版轨迹样式) ---")
    
    # 注意：请确保在您的本地环境中已安装 PyTorch 并可访问 CUDA 设备
    DEVICE_ID = 1
    DEVICE = f'cuda:{DEVICE_ID}'
    
    # 1. 加载模型 (无变动)
    print(f"正在加载P-NTFields模型到 {DEVICE}...")
    modelPath = './Experiments/Gib_multi'
    dataPath = './datasets/gibson/'
    model = md.Model(modelPath, dataPath, 3, 2, device=DEVICE)
    model.load('./Experiments/Gib_multi/Model_Epoch_08600_ValLoss_7.122686e-02.pt')
    #model.load('./Experiments/Gib_multi/Model_Epoch_01200_ValLoss_4.309400e-03.pt')
    model.network.to(DEVICE).eval()
    
    gib_id = 0
    B = np.load(f"datasets/gibson/{gib_id}/B.npy")
    B = Variable(torch.Tensor(B)).to(DEVICE)
    print("模型加载完成。")

    # 2. 加载用于可视化的环境 (无变动)
    print("正在加载可视化环境...")
    mesh_filepath = f"datasets/gibson/{gib_id}/mesh_z_up_scaled.off"
    scene_mesh_trimesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh_trimesh.apply_scale(20)

    scene_mesh_o3d = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(scene_mesh_trimesh.vertices),
        triangles=o3d.utility.Vector3iVector(scene_mesh_trimesh.faces)
    )
    scene_mesh_o3d.compute_vertex_normals()
    print("环境加载完成。")

    # 3. 定义起点和终点 (无变动)
    x_init_test = (-6, -7, -6)
    x_goal_test = (2, 7, -2.5)

    # 4. 执行单次规划 (无变动)
    path, planning_time = plan_pntfields_once(model, B, x_init_test, x_goal_test)

    print(f"规划用时: {planning_time:.4f} 秒")
    if path is not None:
        print("已找到路径！现在进行可视化...")
        
        geometries = [scene_mesh_o3d]
        start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.3).translate(x_init_test)
        start_sphere.paint_uniform_color([0, 1, 0]) # 绿色: 起点
        goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.3).translate(x_goal_test)
        goal_sphere.paint_uniform_color([1, 0, 0]) # 红色: 终点
        geometries.extend([start_sphere, goal_sphere])

        # --- [核心修改] ---
        # 移除了旧的 o3d.geometry.LineSet 创建方式
        # 改为调用新的 create_path_visual 函数来生成更平滑、更粗的轨迹
        print("正在生成改进的轨迹样式...")
        path_color = [0, 0, 1] # 蓝色: 轨迹
        path_radius = 0.08      # 设置轨迹的粗细
        path_geometries = create_path_visual(path, color=path_color, radius=path_radius)
        geometries.extend(path_geometries)
        # --- [修改结束] ---

        # 使用和原来一样的 draw_geometries 函数，保持交互式视图不变
        o3d.visualization.draw_geometries(
            geometries, 
            window_name="P-NTFields 单次规划结果 (改进轨迹样式)"
        )
        
    else:
        print("未能找到路径。")
# 文件: test/visualize_all_paths.py (最终版 - 集成HDSPI并更名P-NTFields)
# 描述: 在同一场景中可视化五种算法的规划路径，并对RRT*的结果进行B样条平滑处理。

import sys
import os
import torch
from torch.autograd import Variable
import numpy as np
import trimesh
import open3d as o3d
from tqdm import tqdm

from scipy.interpolate import splprep, splev

# --- 路径设置 ---
project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

# --- 导入所有需要的规划器函数和类 ---
from models import model_res_sigmoid_multi as md
from gib_plan import plan_pntfields_once
from gib_plan_hdspi import plan_hdspi_once  # [新增] 导入 HDSPI 规划器
from rrt_algorithms.rrt.rrt_star import RRTStar
from gib_plan_rrt_baseline import MeshSearchSpace, plan_rrt_star_once
from gib_plan_apf_baseline import plan_apf_once
from gib_plan_fmm_baseline import plan_fmm_once as plan_fmm_once_robust


# =================================================================
# --- 可视化与平滑辅助函数 (保持不变) ---
# =================================================================

def smooth_path_bspline(path, num_points=200, degree=3):
    """使用B样条插值平滑路径。"""
    if path is None or len(path) < degree + 1:
        return path
    x, y, z = path.T
    tck, u = splprep([x, y, z], s=0, k=degree)
    u_new = np.linspace(u.min(), u.max(), num_points)
    x_new, y_new, z_new = splev(u_new, tck)
    return np.vstack((x_new, y_new, z_new)).T

def create_path_visual(path, color, radius=0.06):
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
        rotation_axis = np.cross(z_axis, direction)
        angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length)
        if np.allclose(np.abs(np.dot(z_axis, direction)), 1.0):
             if direction[2] < 0:
                  rotation_matrix = cylinder.get_rotation_matrix_from_xyz((np.pi, 0, 0))
                  cylinder.rotate(rotation_matrix, center=(0, 0, 0))
        else:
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

def create_rrt_tree_visual(rrt_object, color, radius=0.03):
    """可视化RRT*生成的探索树"""
    if rrt_object is None: return []
    tree = rrt_object.trees[0]
    geometries = []
    for child, parent in tree.E.items():
        if parent is None: continue
        geometries.extend(create_path_visual(np.array([parent, child]), color, radius))
    return geometries

# =================================================================
# --- 主执行函数 ---
# =================================================================

if __name__ == '__main__':
    print("--- 多算法路径统一可视化 (P-NTFields, HDSPI, RRT*, APF, FMM) ---")

    # --- 1. 定义任务和场景 ---
    SCENE_NAME, TASK_ID = 'sim', 'sim_task' #6,-1,6,-10,11,-10
    #START_POINT, GOAL_POINT = (-4.5, -1.5, -3), (7, 7, 2.5)
    #START_POINT, GOAL_POINT = (6, -1, 6), (-10, 11, -10)
    START_POINT, GOAL_POINT = (6, 7, 7), (-9, -12, -2)
    
    print(f"场景: {SCENE_NAME}, 任务: {TASK_ID}\n起点: {START_POINT}, 终点: {GOAL_POINT}\n")

    # --- 2. 加载通用环境资源 ---
    print("正在加载环境网格...")
    mesh_filepath = f"datasets/sim/0/mesh_z_up_scaled.off"
    scene_mesh_trimesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh_trimesh.apply_scale(20)
    scene_mesh_o3d = o3d.io.read_triangle_mesh(mesh_filepath)
    scene_mesh_o3d.scale(20, center=(0,0,0))
    scene_mesh_o3d.compute_vertex_normals()
    print("环境加载完成。\n")

    # --- 3. 准备各个算法的专属资源 ---
    # [名称修改]
    print("正在加载 P-NTFields 模型...")
    pntfields_model_path, pntfields_data_path = './Experiments/Gib_multi_sim', './datasets/sim/'
    pntfields_model = md.Model(pntfields_model_path, pntfields_data_path, 3, 2, device='cuda:0')
    pntfields_model.load('./Experiments/Gib_multi_sim/Model_Epoch_03000_ValLoss_5.275450e-03.pt')
    pntfields_model.network.eval()
    B_pntfields = Variable(torch.Tensor(np.load(f"{pntfields_data_path}/0/B.npy"))).to('cuda:0')
    print("P-NTFields 模型加载完成。")

    # [新增] HDSPI 模型加载
    print("正在加载 HDSPI 模型...")
    hdspi_model_path = './Experiments/Gib_multi_sim_ID'
    hdspi_data_path = './datasets/sim_ID/'
    hdspi_model = md.Model(hdspi_model_path, hdspi_data_path, 3, 2, device='cuda:0') # 假设 HDSPI 在 cuda:1
    hdspi_model.load('./Experiments/Gib_multi_sim_ID/Model_Epoch_03000_ValLoss_4.308840e-03.pt')
    hdspi_model.network.to('cuda:0').eval()
    B_hdspi = Variable(torch.Tensor(np.load(f"{hdspi_data_path}/0/B.npy"))).to('cuda:0')
    print("HDSPI 模型加载完成。")

    print("正在准备 RRT* 搜索空间...")
    X_dimensions = np.array([(-15, 15), (-15, 15), (-15, 15)])
    rrt_search_space = MeshSearchSpace(X_dimensions, scene_mesh_trimesh, safety_margin=0.01)
    print("RRT* 准备完成。")

    # --- 4. 运行所有算法并收集路径 ---
    all_paths = {}
    
    # [名称修改]
    print("\n正在规划路径: P-NTFields...")
    path_pinn, _ = plan_pntfields_once(pntfields_model, B_pntfields, START_POINT, GOAL_POINT)
    all_paths['P-NTFields'] = {'path': path_pinn, 'success': path_pinn is not None}
    print(f"P-NTFields 规划 {'成功' if all_paths['P-NTFields']['success'] else '失败'}")
    
    # [新增] HDSPI 规划
    print("\n正在规划路径: HDSPI...")
    path_hdspi, _ = plan_hdspi_once(hdspi_model, B_hdspi, START_POINT, GOAL_POINT)
    all_paths['HDSPI'] = {'path': path_hdspi, 'success': path_hdspi is not None}
    print(f"HDSPI 规划 {'成功' if all_paths['HDSPI']['success'] else '失败'}")

    print("正在规划路径: RRT*...")
    path_rrt, _, rrt_obj = plan_rrt_star_once(rrt_search_space, START_POINT, GOAL_POINT, max_samples=4096)
    if path_rrt is not None:
        print("RRT* 路径规划成功，正在进行平滑处理...")
        path_rrt_smoothed = smooth_path_bspline(path_rrt)
    else:
        path_rrt_smoothed = None
    all_paths['RRT*'] = {'path': path_rrt_smoothed, 'success': path_rrt is not None, 'tree': rrt_obj}
    print(f"RRT* 规划 {'成功' if all_paths['RRT*']['success'] else '失败'}")

    print("正在规划路径: APF...")
    path_apf, _ = plan_apf_once(scene_mesh_trimesh, START_POINT, GOAL_POINT, max_iter=2000)
    all_paths['APF'] = {'path': path_apf, 'success': path_apf is not None and len(path_apf) > 1}
    print(f"APF 规划 {'完成' if all_paths['APF']['success'] else '失败'}")
    
    print("正在规划路径: FMM...")
    path_fmm, _, fmm_success = plan_fmm_once_robust(scene_mesh_trimesh, START_POINT, GOAL_POINT, voxel_size=0.15)
    all_paths['FMM'] = {'path': path_fmm, 'success': fmm_success}
    print(f"FMM 规划 {'成功' if all_paths['FMM']['success'] else '失败'}")

    # --- 5. 准备可视化对象 ---
    print("\n正在生成可视化对象...")
    geometries_to_draw = [scene_mesh_o3d]
    colors = {
        'P-NTFields': [217/255, 48/255, 48/255], # 红色
        'HDSPI':      [148/255, 0/255, 211/255],  # [新增] 紫色
        'RRT*':       [28/255, 128/255, 217/255], # 蓝色
        'APF':        [11/255, 168/255, 11/255],  # 绿色
        'FMM':        [242/255, 125/255, 12/255], # 橙色
    }
    
    start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.4).translate(START_POINT).paint_uniform_color([0.2, 0.2, 0.2])
    goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.4).translate(GOAL_POINT).paint_uniform_color([0.9, 0.9, 0.1])
    geometries_to_draw.extend([start_sphere, goal_sphere])
    
    for name, result in all_paths.items():
        if name == 'RRT*' and not result['success']:
            print(f"为失败的 RRT* 生成探索树可视化...")
            tree_geometries = create_rrt_tree_visual(result['tree'], colors[name], radius=0.03)
            geometries_to_draw.extend(tree_geometries)
        elif result['path'] is not None:
            print(f"为 {name} 生成路径可视化...")
            path_geometries = create_path_visual(result['path'], colors[name], radius=0.08)
            geometries_to_draw.extend(path_geometries)

    # --- 6. 显示最终结果 ---
    print("\n所有对象已准备就绪。正在打开可视化窗口...")
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"所有算法路径对比: {TASK_ID}", width=1600, height=900)
    for geom in geometries_to_draw: vis.add_geometry(geom)
    opt = vis.get_render_option()
    opt.mesh_show_back_face = True
    ctr = vis.get_view_control()
    ctr.set_zoom(0.6)
    ctr.rotate(10.0, -100.0)
    vis.run()
    vis.destroy_window()
    print("可视化窗口已关闭。")
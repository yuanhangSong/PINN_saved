#保存所有轨迹csv版本 不只是sim场景
# 文件: test/visualize_all_paths_sim.py (已增加CSV导出功能)
# 描述: 在sim场景中可视化多种算法的路径，并分别将每条成功生成的轨迹保存为CSV文件。
# !!!拓展为各个场景的csv统计!!!
#{'id': 'gibson_task_01', 'start': (-2.5, -3.5, -3), 'goal': (7, 7, 2.5)},
#{'id': 'gibson_task_02', 'start': (6, -1, 6), 'goal': (2, 7, 2.5)},
#{'id': 'cubes_task_01', 'start': (-4.5, -1.5, -3), 'goal': (7, 7, 2.5)},#方块1
#{'id': 'cubes_task_02', 'start': (-8, 6, 6), 'goal': (0, -4, 0)},#方块2
#{'id': 'wilds_task_01', 'start': (-6, -8.5, 0), 'goal': (7, 7, 2.5)},#wilds1
#{'id': 'wilds_task_02', 'start': (8, -7, 0), 'goal': (-1, 7, 2.5)},#wilds2
import sys
import os
import torch
from torch.autograd import Variable
import numpy as np
import trimesh
import open3d as o3d
from tqdm import tqdm

from scipy.interpolate import splprep, splev

# --- [新增] 导入 signal 和 contextlib 用于实现轻量级超时控制 ---
import signal
import contextlib

# --- 路径设置 ---
project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

# --- 导入所有需要的规划器函数和类 ---
from models import model_res_sigmoid_multi as md
from gib_plan import plan_pntfields_once
from gib_plan_hdspi import plan_hdspi_once
from rrt_algorithms.rrt.rrt_star import RRTStar
from gib_plan_rrt_baseline import MeshSearchSpace, plan_rrt_star_once
from gib_plan_apf_baseline import plan_apf_once
from gib_plan_fmm_baseline import plan_fmm_once as plan_fmm_once_robust

# --- [新增] 定义超时异常和上下文管理器 (仅在Linux/macOS生效) ---
class TimeoutError(Exception):
    pass

def handler(signum, frame):
    raise TimeoutError("Timeout reached")

@contextlib.contextmanager
def timeout(seconds):
    if sys.platform != "win32":
        signal.signal(signal.SIGALRM, handler)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0) # 确保取消闹钟
    else:
        yield # 在Windows上，此上下文管理器不执行任何操作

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
    print("--- 多算法路径统一可视化 (sim 场景) ---")
    #{'id': 'gibson_task_01', 'start': (-2.5, -3.5, -3), 'goal': (7, 7, 2.5)},
    #{'id': 'gibson_task_02', 'start': (6, -1, 6), 'goal': (2, 7, 2.5)},
    #{'id': 'cubes_task_01', 'start': (-4.5, -1.5, -3), 'goal': (7, 7, 2.5)},#方块1
    #{'id': 'cubes_task_02', 'start': (-8, 6, 6), 'goal': (0, -4, 0)},#方块2
    #{'id': 'wilds_task_01', 'start': (-6, -8.5, 0), 'goal': (7, 7, 2.5)},#wilds1
    #{'id': 'wilds_task_02', 'start': (8, -7, 0), 'goal': (-1, 7, 2.5)},#wilds2
    # --- 1. 定义任务和场景 ---
    SCENE_NAME, TASK_ID = 'sim', 'sim_task'
    #START_POINT, GOAL_POINT = (-7, -5.25, -2), (3, 5, 7) #原始sim
    #START_POINT, GOAL_POINT = (-2.5, -3.5, -3), (7, 7, 2.5)#gibson1
    START_POINT, GOAL_POINT = (6, -1, 6), (2, 7, 2.5)#gibson2
    #START_POINT, GOAL_POINT = (-4.5, -1.5, -3), (7, 7, 2.5)#cubes1
    #START_POINT, GOAL_POINT = (-8, 6, 6), (0, -4, 0)#cubes2
    
    
    
    print(f"场景: {SCENE_NAME}, 任务: {TASK_ID}\n起点: {START_POINT}, 终点: {GOAL_POINT}\n")
    
    # --- [新增] 定义CSV输出目录 ---
    OUTPUT_CSV_DIR = "output_paths"
    os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)

    # --- 2. 加载通用环境资源 ---
    print("正在加载环境网格...")
    #mesh_filepath = f"datasets/sim/0/mesh_z_up_scaled.off" #原始sim
    
    mesh_filepath = f"datasets/gibson/0/mesh_z_up_scaled.off"
    #mesh_filepath = f"datasets/c3d02/0/mesh_z_up_scaled.off"
    #mesh_filepath = f"datasets/gibson_c3d/0/mesh_z_up_scaled.off"
    
    scene_mesh_trimesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh_trimesh.apply_scale(20)
    scene_mesh_o3d = o3d.io.read_triangle_mesh(mesh_filepath)
    scene_mesh_o3d.scale(20, center=(0,0,0))
    scene_mesh_o3d.compute_vertex_normals()
    print("环境加载完成。\n")

    # --- 3. 准备各个算法的专属资源 ---
    DEVICE = 'cuda:0'
    print(f"正在加载 P-NTFields 模型到 {DEVICE}...")
    #pntfields_model_path, pntfields_data_path = './Experiments/Gib_multi_sim', './datasets/sim/'
    
    pntfields_model_path, pntfields_data_path = './Experiments/Gib_multi', './datasets/gibson/'
    #pntfields_model_path, pntfields_data_path = './Experiments/c3d02', './datasets/c3d02/'
    #pntfields_model_path, pntfields_data_path = './Experiments/Gib_multi_c3d', './datasets/gibson_c3d/'
    
    pntfields_model = md.Model(pntfields_model_path, pntfields_data_path, 3, 2, device=DEVICE)
    #pntfields_model.load('./Experiments/Gib_multi_sim/Model_Epoch_01600_ValLoss_3.432395e-03.pt')
    
    pntfields_model.load('./Experiments/Gib_multi/Model_Epoch_08600_ValLoss_7.122686e-02.pt')
    #pntfields_model.load('./Experiments/c3d02/Model_Epoch_04500_ValLoss_7.951899e-03.pt')
    #pntfields_model.load('./Experiments/Gib_multi_c3d/Model_Epoch_07900_ValLoss_4.329866e-02.pt')
    
    pntfields_model.network.to(DEVICE).eval()
    B_pntfields = Variable(torch.Tensor(np.load(f"{pntfields_data_path}/0/B.npy"))).to(DEVICE)
    print("P-NTFields 模型加载完成。")

    print(f"正在加载 HDSPI 模型到 {DEVICE}...")
    #hdspi_model_path, hdspi_data_path = './Experiments/Gib_multi_sim_ID', './datasets/sim_ID/'
    
    hdspi_model_path, hdspi_data_path = './Experiments/Gib_multi_ID', './datasets/gibson_ID/'
    #hdspi_model_path, hdspi_data_path = './Experiments/c3d02_ID', './datasets/c3d02_ID/'
    #hdspi_model_path, hdspi_data_path = './Experiments/Gib_multi_c3d_ID', './datasets/gibson_c3d_ID/'
    
    hdspi_model = md.Model(hdspi_model_path, hdspi_data_path, 3, 2, device=DEVICE)
    #hdspi_model.load('./Experiments/Gib_multi_sim_ID/Model_Epoch_03000_ValLoss_4.396441e-03.pt')
    
    hdspi_model.load('./Experiments/Gib_multi_ID/Model_Epoch_10000_ValLoss_1.238972e-01.pt')
    #hdspi_model.load('./Experiments/c3d02_ID/Model_Epoch_01700_ValLoss_2.301404e-03.pt')
    #hdspi_model.load('./Experiments/Gib_multi_c3d_ID/Model_Epoch_10000_ValLoss_3.608499e-02.pt')
    
    hdspi_model.network.to(DEVICE).eval()
    B_hdspi = Variable(torch.Tensor(np.load(f"{hdspi_data_path}/0/B.npy"))).to(DEVICE)
    print("HDSPI 模型加载完成。")

    print("正在准备 RRT* 搜索空间...")
    X_dimensions = np.array([(-15, 15), (-15, 15), (-15, 15)])
    rrt_search_space = MeshSearchSpace(X_dimensions, scene_mesh_trimesh, safety_margin=0.01)
    print("RRT* 准备完成。")

    # --- 4. 运行所有算法并收集/保存路径 ---
    all_paths = {}
    
    print("\n正在规划路径: P-NTFields...")
    path_pinn, _ = plan_pntfields_once(pntfields_model, B_pntfields, START_POINT, GOAL_POINT)
    all_paths['P-NTFields'] = {'path': path_pinn, 'success': path_pinn is not None}
    print(f"P-NTFields 规划 {'成功' if all_paths['P-NTFields']['success'] else '失败'}")
    if all_paths['P-NTFields']['success']:
        csv_path = os.path.join(OUTPUT_CSV_DIR, f"P-NTFields_{SCENE_NAME}_{TASK_ID}_path.csv")
        np.savetxt(csv_path, all_paths['P-NTFields']['path'], delimiter=',', header='x,y,z', comments='')
        print(f"  -> 路径已保存到 {csv_path}")

    print("\n正在规划路径: HDSPI...")
    path_hdspi, _ = plan_hdspi_once(hdspi_model, B_hdspi, START_POINT, GOAL_POINT)
    all_paths['HDSPI'] = {'path': path_hdspi, 'success': path_hdspi is not None}
    print(f"HDSPI 规划 {'成功' if all_paths['HDSPI']['success'] else '失败'}")
    if all_paths['HDSPI']['success']:
        csv_path = os.path.join(OUTPUT_CSV_DIR, f"HDSPI_{SCENE_NAME}_{TASK_ID}_path.csv")
        np.savetxt(csv_path, all_paths['HDSPI']['path'], delimiter=',', header='x,y,z', comments='')
        print(f"  -> 路径已保存到 {csv_path}")

    print("\n正在规划路径: RRT*...")
    # --- [核心修改] 使用带60秒超时的try...except块来运行RRT* ---
    try:
        with timeout(60):
            path_rrt, _, rrt_obj = plan_rrt_star_once(rrt_search_space, START_POINT, GOAL_POINT, max_samples=4096)
    except TimeoutError:
        print("RRT* 规划超过60秒，被强制中断。")
        path_rrt, rrt_obj = None, None # 超时后，路径和rrt对象都为None

    path_rrt_smoothed = None
    if path_rrt is not None:
        print("RRT* 路径规划成功，正在进行平滑处理...")
        path_rrt_smoothed = smooth_path_bspline(path_rrt)
    all_paths['RRT*'] = {'path': path_rrt_smoothed, 'success': path_rrt is not None, 'tree': rrt_obj}
    print(f"RRT* 规划 {'成功' if all_paths['RRT*']['success'] else '失败'}")
    if all_paths['RRT*']['success']:
        csv_path = os.path.join(OUTPUT_CSV_DIR, f"RRT-Star_{SCENE_NAME}_{TASK_ID}_path.csv")
        np.savetxt(csv_path, all_paths['RRT*']['path'], delimiter=',', header='x,y,z', comments='')
        print(f"  -> 平滑后路径已保存到 {csv_path}")

    print("\n正在规划路径: APF...")
    path_apf, _ = plan_apf_once(scene_mesh_trimesh, START_POINT, GOAL_POINT, max_iter=2000)#2000
    all_paths['APF'] = {'path': path_apf, 'success': path_apf is not None and len(path_apf) > 1}
    print(f"APF 规划 {'完成' if all_paths['APF']['success'] else '失败'}")
    if all_paths['APF']['success']:
        csv_path = os.path.join(OUTPUT_CSV_DIR, f"APF_{SCENE_NAME}_{TASK_ID}_path.csv")
        np.savetxt(csv_path, all_paths['APF']['path'], delimiter=',', header='x,y,z', comments='')
        print(f"  -> 路径已保存到 {csv_path}")
    
    print("\n正在规划路径: FMM...")
    path_fmm, _, fmm_success = plan_fmm_once_robust(scene_mesh_trimesh, START_POINT, GOAL_POINT, voxel_size=0.15)
    all_paths['FMM'] = {'path': path_fmm, 'success': fmm_success}
    print(f"FMM 规划 {'成功' if all_paths['FMM']['success'] else '失败'}")
    #if all_paths['FMM']['success']:
    csv_path = os.path.join(OUTPUT_CSV_DIR, f"FMM_{SCENE_NAME}_{TASK_ID}_path.csv")
    np.savetxt(csv_path, all_paths['FMM']['path'], delimiter=',', header='x,y,z', comments='')
    print(f"  -> 路径已保存到 {csv_path}")

    # --- 5. 准备可视化对象 ---
    print("\n正在生成可视化对象...")
    geometries_to_draw = [scene_mesh_o3d]
    colors = {
        'P-NTFields': [217/255, 48/255, 48/255], 'HDSPI': [148/255, 0/255, 211/255],
        'RRT*': [28/255, 128/255, 217/255], 'APF': [11/255, 168/255, 11/255],
        'FMM': [242/255, 125/255, 12/255],
    }
    
    start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2).translate(START_POINT).paint_uniform_color([0.2, 0.2, 0.2])
    goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2).translate(GOAL_POINT).paint_uniform_color([0.9, 0.9, 0.1])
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
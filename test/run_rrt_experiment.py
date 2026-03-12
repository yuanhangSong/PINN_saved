# 指标 总指挥
# 先设10次
# 文件: test/run_rrt_experiment.py (最终修正版)
        #{'id': 'gibson_task_02', 'start': (6, -1, 6), 'goal': (2, 7, 2.5)},
        #{'id': 'cubes_task_01', 'start': (-4.5, -1.5, -3), 'goal': (7, 7, 2.5)},
        #{'id': 'cubes_task_02', 'start': (-8, 6, 6), 'goal': (0, -4, 0)},
        #{'id': 'wilds_task_01', 'start': (-6, -8.5, 0), 'goal': (7, 7, 2.5)},
        #{'id': 'wilds_task_02', 'start': (8, -7, 0), 'goal': (-1, 7, 2.5)},
# 文件: test/run_rrt_experiment.py (最终修正版 - 移除强制中断，改为15秒成功判断)

import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

import numpy as np
import trimesh
import pandas as pd
from tqdm import tqdm
import open3d as o3d
# --- [修改] 移除 multiprocessing 模块的导入 ---

# 从我们修改好的模块和新创建的模块中导入函数
from gib_plan_rrt_baseline import MeshSearchSpace, plan_rrt_star_once
from evaluate_metrics import (
    calculate_path_length, calculate_safety_margin,
    calculate_smoothness, analyze_and_save_results
)

def visualize_rrt_tree(rrt_object, scene_mesh_o3d, start_point, goal_point):
    """可视化RRT生成的树（无论成功与否）"""
    # ... (此函数内容保持不变) ...
    if rrt_object is None:
        print("  [可视化警告] RRT对象不存在，无法可视化。")
        return
        
    print("\n正在准备可视化RRT*的探索树...")
    
    tree = rrt_object.trees[0]
    edges = tree.E
    points, lines, point_to_idx = [], [], {}

    for child, parent in edges.items():
        if parent is None: continue
        if tuple(child) not in point_to_idx:
            point_to_idx[tuple(child)] = len(points)
            points.append(child)
        if tuple(parent) not in point_to_idx:
            point_to_idx[tuple(parent)] = len(points)
            points.append(parent)
        lines.append([point_to_idx[tuple(parent)], point_to_idx[tuple(child)]])

    if not points:
        print("树中没有可供可视化的节点。")
        return

    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points),
        lines=o3d.utility.Vector2iVector(lines)
    )
    line_set.paint_uniform_color([0, 0, 1])

    start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.3)
    start_sphere.translate(start_point).paint_uniform_color([0, 1, 0])

    goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.3)
    goal_sphere.translate(goal_point).paint_uniform_color([1, 0, 0])

    print("可视化窗口已打开。关闭窗口后程序将继续。")
    o3d.visualization.draw_geometries([scene_mesh_o3d, line_set, start_sphere, goal_sphere])

# --- [修改] 移除 planning_worker 包装函数 ---

if __name__ == '__main__':
    # --- 实验设置 ---
    VISUALIZE_FIRST_FAILURE = False
    NUM_TRIALS_PER_TASK = 48
    # --- [修改] 移除 PLANNING_TIMEOUT 设置 ---

    # --- 输出文件设置 ---
    output_dir = "metrics"
    os.makedirs(output_dir, exist_ok=True)
    LOG_FILE_PATH = os.path.join(output_dir, 'rrt_star_experiment_log.csv')
    RESULT_FILE_PATH = os.path.join(output_dir, 'rrt_star_summary_results.txt')

    # --- 任务定义 ---
    test_tasks = [
        #{'id': 'gibson_task_01', 'start': (-2.5, -3.5, -3), 'goal': (7, 7, 2.5)},
        #{'id': 'gibson_task_02', 'start': (6, -1, 6), 'goal': (2, 7, 2.5)},
        {'id': 'cubes_task_01', 'start': (-4.5, -1.5, -3), 'goal': (7, 7, 2.5)},
        #{'id': 'cubes_task_02', 'start': (-8, 6, 6), 'goal': (0, -4, 0)},
        #{'id': 'wilds_task_01', 'start': (-6, -8.5, 0), 'goal': (7, 7, 2.5)},
        #{'id': 'wilds_task_02', 'start': (8, -7, 0), 'goal': (-1, 7, 2.5)},
    ]

    # --- 环境加载 ---
    print("正在加载环境...")
    gib_id = 0
    #mesh_filepath = f"datasets/gibson/{gib_id}/mesh_z_up_scaled.off"
    mesh_filepath = f"datasets/c3d02/{gib_id}/mesh_z_up_scaled.off"
    #mesh_filepath = f"datasets/gibson_c3d/{gib_id}/mesh_z_up_scaled.off"
    
    
    X_dimensions = np.array([(-15, 15), (-15, 15), (-15, 15)])
    
    scene_mesh_trimesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh_trimesh.apply_scale(20)
    search_space = MeshSearchSpace(X_dimensions, scene_mesh_trimesh, safety_margin=0.01)
    
    scene_mesh_o3d = o3d.io.read_triangle_mesh(mesh_filepath)
    scene_mesh_o3d.scale(20, center=(0,0,0))
    scene_mesh_o3d.compute_vertex_normals()
    print("环境加载完成。")

    # --- 准备日志文件 ---
    log_columns = ['task_id', 'trial_num', 'success', 'planning_time', 'path_length', 'smoothness', 'safety_margin']
    if not os.path.exists(LOG_FILE_PATH):
        pd.DataFrame(columns=log_columns).to_csv(LOG_FILE_PATH, index=False)

    # --- 实验主循环 ---
    for task in test_tasks:
        print(f"\n===== 正在执行 RRT*: {task['id']} (起点: {task['start']}, 终点: {task['goal']}) =====")
        
        if not all(search_space.obstacle_free(p) for p in [task['start'], task['goal']]):
            print(f"  [错误] 任务 {task['id']} 的起点或终点位于障碍物内部！跳过此任务。")
            continue

        for i in tqdm(range(NUM_TRIALS_PER_TASK), desc=f"  任务 {task['id']}"):
            
            # --- [核心修改] 恢复为直接调用规划函数 ---
            path, planning_time, rrt_object = plan_rrt_star_once(
                search_space, task['start'], task['goal'], max_samples=4096
            )

            # 可视化首次失败
            if path is None and VISUALIZE_FIRST_FAILURE:
                visualize_rrt_tree(rrt_object, scene_mesh_o3d, task['start'], task['goal'])
                VISUALIZE_FIRST_FAILURE = False

            # --- 记录结果 ---
            # 成功的定义是：路径找到 且 规划时间 < 15秒
            is_path_found = path is not None
            success = is_path_found and (planning_time < 15.0)

            # 只有在成功时才计算指标，否则指标为0
            final_path = path if success else None

            path_len = calculate_path_length(final_path)
            safety = calculate_safety_margin(final_path, search_space.mesh)
            smooth = calculate_smoothness(final_path)

            new_log_entry = pd.DataFrame([{
                'task_id': task['id'], 'trial_num': i + 1, 'success': success,
                'planning_time': planning_time, 'path_length': path_len,
                'smoothness': smooth, 'safety_margin': safety
            }])

            new_log_entry[log_columns].to_csv(LOG_FILE_PATH, mode='a', header=False, index=False)

    # --- 所有任务完成后，进行最终分析 ---
    print("\n所有规划任务已完成。正在从日志文件计算最终统计结果...")
    analyze_and_save_results(LOG_FILE_PATH, RESULT_FILE_PATH)
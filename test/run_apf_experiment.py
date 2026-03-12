# 文件: test/run_apf_experiment.py (已修正)
# 描述: APF算法的批量实验运行脚本，用于生成性能评估数据。
#{'id': 'gibson_task_01', 'start': (-2.5, -3.5, -3), 'goal': (7, 7, 2.5)},
        #{'id': 'gibson_task_02', 'start': (6, -1, 6), 'goal': (2, 7, 2.5)},
        #{'id': 'cubes_task_01', 'start': (-4.5, -1.5, -3), 'goal': (7, 7, 2.5)},#方块
        #{'id': 'cubes_task_02', 'start': (-8, 6, 6), 'goal': (0, -4, 0)},#方块2
        #{'id': 'wilds_task_01', 'start': (-6, -8.5, 0), 'goal': (7, 7, 2.5)},#wilds1
        #{'id': 'wilds_task_02', 'start': (8, -7, 0), 'goal': (-1, 7, 2.5)},#wilds2
# 文件: test/run_apf_experiment.py (已更新为调用Grid-Based APF)
# 描述: APF算法的批量实验运行脚本，用于生成性能评估数据。
# 文件: test/run_apf_experiment.py (已更新为带超时控制的Grid-Based APF)
# 描述: APF算法的批量实验运行脚本，增加了超时中断机制以提高实验效率。

import sys
import os
# --- [新增] 导入 multiprocessing 模块用于创建带超时的进程 ---
import multiprocessing as mp
import time

project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

import numpy as np
import trimesh
import pandas as pd
from tqdm import tqdm

from gib_plan_apf_baseline import plan_apf_grid_once

from evaluate_metrics import (
    calculate_path_length,
    calculate_smoothness,
    calculate_safety_margin,
    analyze_and_save_results
)

# --- [新增] 定义一个包装函数，用于在独立进程中运行规划算法 ---
# 这个函数是实现超时控制的关键。它会执行规划，并将结果放入一个队列中，以便主进程可以获取。
def planning_worker(queue, scene_mesh, start, goal, voxel_size, step_size, max_iter, k_rep, influence_radius, goal_threshold):
    """
    在独立进程中运行 plan_apf_grid_once 的工作函数。
    """
    try:
        path, planning_time = plan_apf_grid_once(
            scene_mesh, start, goal,
            voxel_size=voxel_size,
            step_size=step_size,
            max_iter=max_iter,
            k_rep=k_rep,
            influence_radius=influence_radius,
            goal_threshold=goal_threshold
        )
        # 将结果放入队列
        queue.put((path, planning_time))
    except Exception as e:
        # 如果规划函数内部出现任何异常，也返回一个失败结果
        print(f"  [子进程错误] Planning failed with exception: {e}")
        queue.put((None, -1.0)) # 使用-1.0作为错误标识


if __name__ == '__main__':
    # --- 实验设置 ---
    NUM_TRIALS_PER_TASK = 50
    # --- [核心修改] 设定一个规划超时时间（秒） ---
    PLANNING_TIMEOUT = 15.0 # 如果规划超过10秒，将被强制中断

    output_dir = "metrics"
    os.makedirs(output_dir, exist_ok=True)
    LOG_FILE_PATH = os.path.join(output_dir, 'apf_experiment_log.csv')
    RESULT_FILE_PATH = os.path.join(output_dir, 'apf_summary_results.txt')

    test_tasks = [
        #{'id': 'gibson_task_01', 'start': (-2.5, -3.5, -3), 'goal': (7, 7, 2.5)},
        #{'id': 'gibson_task_02', 'start': (6, -1, 6), 'goal': (2, 7, 2.5)},
        {'id': 'cubes_task_01', 'start': (-4.5, -1.5, -3), 'goal': (7, 7, 2.5)},#方块
        #{'id': 'cubes_task_02', 'start': (-8, 6, 6), 'goal': (0, -4, 0)},#方块2
        #{'id': 'wilds_task_01', 'start': (-6, -8.5, 0), 'goal': (7, 7, 2.5)},#wilds1
        #{'id': 'wilds_task_02', 'start': (8, -7, 0), 'goal': (-1, 7, 2.5)},#wilds2
    ]

    # --- 环境加载 ---
    print("正在加载环境...")
    gib_id = 0
    #mesh_filepath = f"datasets/gibson/{gib_id}/mesh_z_up_scaled.off"
    mesh_filepath = f"datasets/c3d02/{gib_id}/mesh_z_up_scaled.off"
    #mesh_filepath = f"datasets/gibson_c3d/{gib_id}/mesh_z_up_scaled.off"
    
    scene_mesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh.apply_scale(20)
    print("环境加载完成。")

    # --- 准备日志文件 ---
    log_columns = [
        'task_id', 'trial_num', 'success', 'planning_time',
        'path_length', 'smoothness', 'safety_margin'
    ]
    if not os.path.exists(LOG_FILE_PATH):
        pd.DataFrame(columns=log_columns).to_csv(LOG_FILE_PATH, index=False)

    # --- 实验主循环 ---
    for task in test_tasks:
        print(f"\n===== 正在执行 Grid-Based APF: {task['id']} =====")

        for i in tqdm(range(NUM_TRIALS_PER_TASK), desc=f"  任务 {task['id']}"):
            
            # --- [核心修改] 使用 multiprocessing 实现超时控制 ---
            # 1. 创建一个队列用于从子进程接收结果
            result_queue = mp.Queue()
            
            # 2. 定义传递给子进程的参数
            args = (
                result_queue, scene_mesh,
                task['start'], task['goal'],
                0.4, 0.2, 2000, 50.0, 4.0, 0.4
            )
            
            # 3. 创建并启动子进程
            process = mp.Process(target=planning_worker, args=args)
            process.start()
            
            # 4. 等待子进程结束，但最长不超过 PLANNING_TIMEOUT 秒
            process.join(timeout=PLANNING_TIMEOUT)
            
            # 5. 检查子进程是否仍在运行 (即是否超时)
            if process.is_alive():
                # --- 超时处理 ---
                # print("  [主进程] 规划超时，正在终止子进程...")
                process.terminate() # 强制终止子进程
                process.join()      # 等待终止完成
                
                path = None
                planning_time = PLANNING_TIMEOUT # 记录规划时间为超时时间
                success = False
                
            else:
                # --- 正常结束处理 ---
                # 从队列中获取结果
                if not result_queue.empty():
                    path, planning_time = result_queue.get()
                    if planning_time < 0: # 检查是否是子进程的错误标识
                        success = False
                        path = None
                        planning_time = PLANNING_TIMEOUT # 同样视为失败
                    else:
                        dist_to_goal = np.linalg.norm(path[-1] - np.array(task['goal'])) if path is not None and len(path) > 0 else float('inf')
                        is_path_found = dist_to_goal < 0.5
                        # 成功判断：路径找到 且 规划时间小于我们设定的阈值
                        success = is_path_found and planning_time < PLANNING_TIMEOUT
                else:
                    # 如果进程结束但队列为空，说明可能在启动时就出错了
                    path = None
                    planning_time = PLANNING_TIMEOUT
                    success = False

            final_path = path if success else None

            # --- 计算指标 (与之前相同) ---
            path_len = calculate_path_length(final_path)
            smooth = calculate_smoothness(final_path)
            safety = calculate_safety_margin(final_path, scene_mesh)

            new_log_entry = pd.DataFrame([{
                'task_id': task['id'], 'trial_num': i + 1, 'success': success,
                'planning_time': planning_time, 'path_length': path_len,
                'smoothness': smooth, 'safety_margin': safety
            }])

            new_log_entry[log_columns].to_csv(LOG_FILE_PATH, mode='a', header=False, index=False)

    # --- 所有任务完成后，进行最终分析 ---
    print("\n所有APF规划任务已完成。正在从日志文件计算最终统计结果...")
    analyze_and_save_results(LOG_FILE_PATH, RESULT_FILE_PATH)
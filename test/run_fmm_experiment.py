# 文件: test/run_fmm_experiment.py (已修正)
# 描述: FMM算法的批量实验运行脚本，用于生成性能评估数据。

import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

import numpy as np
import trimesh
import pandas as pd
from tqdm import tqdm

# 从FMM规划器和评估模块中导入函数
from gib_plan_fmm_baseline import plan_fmm_once
# --- 修正导入：与其它实验的指标保持一致 ---
from evaluate_metrics import (
    calculate_path_length, 
    calculate_smoothness,
    calculate_safety_margin, # <-- 新增导入
    analyze_and_save_results
)

if __name__ == '__main__':
    # --- 实验设置 ---
    NUM_TRIALS_PER_TASK = 50  # 每个任务的重复运行次数
    
    # 定义输出文件的路径
    output_dir = "metrics"
    os.makedirs(output_dir, exist_ok=True)
    LOG_FILE_PATH = os.path.join(output_dir, 'fmm_experiment_log.csv')
    RESULT_FILE_PATH = os.path.join(output_dir, 'fmm_summary_results.txt')

    # 定义测试任务列表 (与RRT*、APF和DS-PINN保持一致)
    test_tasks = [
        #{'id': 'gibson_task_01', 'start': (-2.5, -3.5, -3), 'goal': (7, 7, 2.5)},
        #{'id': 'gibson_task_02', 'start': (6, -1, 6), 'goal': (2, 7, 2.5)},
        {'id': 'cubes_task_01', 'start': (-4.5, -1.5, -3), 'goal': (7, 7, 2.5)},
        #{'id': 'cubes_task_02', 'start': (-8, 6, 6), 'goal': (0, -4, 0)},
        #{'id': 'wilds_task_01', 'start': (-6, -8.5, 0), 'goal': (7, 7, 2.5)},
        #{'id': 'wilds_task_02', 'start': (8, -7, 0), 'goal': (-1, 7, 2.5)},
    ]

    # --- 环境加载 (只需一次) ---
    print("正在加载环境...")
    gib_id = 0
    #mesh_filepath = f"datasets/gibson/{gib_id}/mesh_z_up_scaled.off"
    mesh_filepath = f"datasets/c3d02/{gib_id}/mesh_z_up_scaled.off"
    #mesh_filepath = f"datasets/gibson_c3d/{gib_id}/mesh_z_up_scaled.off"
    
    scene_mesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh.apply_scale(20)
    print("环境加载完成。")

    # --- 准备日志文件 (修正列名) ---
    log_columns = [
        'task_id', 'trial_num', 'success', 'planning_time', 
        'path_length', 'smoothness', 'safety_margin'
    ]
    if not os.path.exists(LOG_FILE_PATH):
        pd.DataFrame(columns=log_columns).to_csv(LOG_FILE_PATH, index=False)

    # --- 实验主循环 ---
    for task in test_tasks:
        print(f"\n===== 正在执行FMM: {task['id']} (起点: {task['start']}, 终点: {task['goal']}) =====")
        
        for i in tqdm(range(NUM_TRIALS_PER_TASK), desc=f"  任务 {task['id']}"):
            
            # [核心修正] 调用FMM规划函数，并正确接收所有三个返回值
            path, planning_time, success_flag = plan_fmm_once(
                scene_mesh, 
                task['start'], 
                task['goal'],
                voxel_size=0.2,       # FMM关键参数：体素大小
                path_step_size=0.5    # 梯度下降步长
            )
            
            # --- 记录结果 ---
            # [核心修正] 直接使用规划器返回的成功标志
            success = success_flag and (planning_time < 15.0)
            
            # 只有当规划器认为成功时，我们才使用完整路径进行评估
            final_path = path if success else None

            # --- 计算指标 (已修正) ---
            path_len = calculate_path_length(final_path)
            smooth = calculate_smoothness(final_path)
            # 新增：计算安全距离
            safety = calculate_safety_margin(final_path, scene_mesh)

            # --- 创建日志条目 (已修正) ---
            new_log_entry = pd.DataFrame([{
                'task_id': task['id'],
                'trial_num': i + 1,
                'success': success,
                'planning_time': planning_time,
                'path_length': path_len,
                'smoothness': smooth,
                'safety_margin': safety # <-- 新增
            }])

            # 将结果追加到CSV文件 (确保列顺序正确)
            new_log_entry[log_columns].to_csv(LOG_FILE_PATH, mode='a', header=False, index=False)

    # --- 所有任务完成后，进行最终分析 ---
    print("\n所有FMM规划任务已完成。正在从日志文件计算最终统计结果...")
    analyze_and_save_results(LOG_FILE_PATH, RESULT_FILE_PATH)
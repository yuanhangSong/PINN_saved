# 文件: test/run_pntfields_experiment.py (由 run_ds_pinn_experiment.py 重命名并修改)

import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch.autograd import Variable
import trimesh

# 从您的模型和我们修改好的规划脚本中导入
from models import model_res_sigmoid_multi as md
from gib_plan import plan_pntfields_once

# 从评估脚本中导入
from evaluate_metrics import (
    calculate_path_length, calculate_safety_margin, calculate_smoothness,
    analyze_and_save_results
)

if __name__ == '__main__':
    # --- 实验设置 ---
    NUM_TRIALS_PER_TASK = 50 

    # --- 输出文件夹设置 ---
    output_dir = "metrics"
    os.makedirs(output_dir, exist_ok=True) 

    # [名称修改] 定义输出文件的路径
    LOG_FILE_PATH = os.path.join(output_dir, 'pntfields_experiment_log.csv')
    RESULT_FILE_PATH = os.path.join(output_dir, 'pntfields_summary_results.txt')
    
    # --- 任务定义 ---
    test_tasks = [
        #{'id': 'gibson_task_01', 'start': (-2.5, -3.5, -3), 'goal': (7, 7, 2.5)},
        #{'id': 'gibson_task_02', 'start': (6, -1, 6), 'goal': (2, 7, 2.5)},
        {'id': 'cubes_task_01', 'start': (-4.5, -1.5, -3), 'goal': (7, 7, 2.5)},#方块1
        #{'id': 'cubes_task_02', 'start': (-8, 6, 6), 'goal': (0, -4, 0)},#方块2
        #{'id': 'wilds_task_01', 'start': (-6, -8.5, 0), 'goal': (7, 7, 2.5)},#wilds1
        #{'id': 'wilds_task_02', 'start': (8, -7, 0), 'goal': (-1, 7, 2.5)},#wilds2
    ]

    # --- 环境加载 (为计算Safety Margin) ---
    print("正在加载用于评估的环境网格...")
    gib_id = 0
    #mesh_filepath = f"datasets/gibson/{gib_id}/mesh_z_up_scaled.off"
    mesh_filepath = f"datasets/c3d02/{gib_id}/mesh_z_up_scaled.off"
    #mesh_filepath = f"datasets/gibson_c3d/{gib_id}/mesh_z_up_scaled.off"
    
    scene_mesh_trimesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh_trimesh.apply_scale(20)
    print("环境加载完成。")

    # --- 模型加载 ---
    print("正在加载P-NTFields模型...")
    
    #modelPath = './Experiments/Gib_multi'
    modelPath = './Experiments/c3d02'#方块
    #modelPath = './Experiments/Gib_multi_c3d'#野外
    
    
    #dataPath = './datasets/gibson/'
    dataPath = './datasets/c3d02/'#方块
    #dataPath = './datasets/gibson_c3d/'
    
    model = md.Model(modelPath, dataPath, 3, 2, device='cuda:0')
    
    #model.load('./Experiments/Gib_multi/Model_Epoch_08600_ValLoss_7.122686e-02.pt')#
    model.load('./Experiments/c3d02/Model_Epoch_04500_ValLoss_7.951899e-03.pt')#方块
    #model.load('./Experiments/Gib_multi_c3d/Model_Epoch_07900_ValLoss_4.329866e-02.pt')#野外
    
    model.network.eval()
    
    #B = np.load(f"datasets/gibson/{gib_id}/B.npy")#
    B = np.load(f"datasets/c3d02/{gib_id}/B.npy")#方块
    #B = np.load(f"datasets/gibson_c3d/{gib_id}/B.npy")#野外环境
   
    B = Variable(torch.Tensor(B)).to('cuda')
    print("模型加载完成。")

    # --- 准备日志文件 ---
    log_columns = [
        'task_id', 'trial_num', 'success', 'planning_time', 
        'path_length', 'smoothness', 'safety_margin'
    ]
    if not os.path.exists(LOG_FILE_PATH):
        pd.DataFrame(columns=log_columns).to_csv(LOG_FILE_PATH, index=False)

    # --- 实验主循环 ---
    for task in test_tasks:
        # [名称修改]
        print(f"\n===== 正在执行 P-NTFields: {task['id']} =====")
        
        for i in tqdm(range(NUM_TRIALS_PER_TASK), desc=f"  任务 {task['id']}"):
            
            path, planning_time = plan_pntfields_once(
                model, 
                B,
                task['start'], 
                task['goal']
            )
            
            # --- 记录结果 ---
            success = path is not None
            
            path_len = calculate_path_length(path)
            safety = calculate_safety_margin(path, scene_mesh_trimesh) if success else 0.0
            smooth = calculate_smoothness(path)

            new_log_entry = pd.DataFrame([{
                'task_id': task['id'], 
                'trial_num': i + 1, 
                'success': success,
                'planning_time': planning_time, 
                'path_length': path_len,
                'smoothness': smooth,
                'safety_margin': safety
            }])
            
            new_log_entry[log_columns].to_csv(LOG_FILE_PATH, mode='a', header=False, index=False)

    # --- 所有任务完成后，进行最终分析 ---
    # [名称修改]
    print("\n所有 P-NTFields 规划任务已完成。正在计算最终统计结果...")
    # 假设P-NTFields的训练时间为2.5小时，您可以根据实际情况修改这个值
    analyze_and_save_results(LOG_FILE_PATH, RESULT_FILE_PATH, training_time=2.5)
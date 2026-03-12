import sys
import torch # 建议添加torch的导入，以便在检查设备时使用
sys.path.append('.')
from models import model_res_sigmoid_multi_back_new2 as md
from os import path

# --- 1. 参数配置 ---
# 您项目中的模型和数据路径
modelPath = './Experiments/Gib_multi_c3d_ID'
dataPath = './datasets/gibson_c3d_ID/'

# --- 2. 自动化运行配置 ---
# 定义每次运行时要生成的日志文件名
log_files_to_generate = ['csv1.csv', 'csv2.csv', 'csv3.csv']

# --- 3. 循环执行训练 ---
# 遍历上面定义的日志文件列表，自动运行三次
for i, log_file in enumerate(log_files_to_generate):
    # --- 打印当前运行状态 ---
    print(f"\n\n=======================================================")
    print(f"========= Starting Automated Run {i+1}/{len(log_files_to_generate)} ==========")
    print(f"=======================================================\n")
    
    # --- 每次循环都重新创建一个全新的模型实例 ---
    # 这确保了每次训练都是从零开始的，不受上一次训练的影响
    model_instance = md.Model(
        ModelPath=modelPath, 
        DataPath=dataPath, 
        dim=3, 
        length=2, 
        device='cuda:2' # 使用您文件中指定的设备
    )
    
    # --- 调用修改后的 train 方法 ---
    # 将当前循环需要使用的日志文件名（例如 "csv1.csv"）传递给 train 方法
    model_instance.train(log_filename=log_file)
    
    # --- 打印本次运行结束状态 ---
    print(f"\n========= Finished Automated Run {i+1}/{len(log_files_to_generate)} ==========")

# --- 所有运行结束后打印最终提示 ---
print("\n\nAll automated training runs have been completed.")
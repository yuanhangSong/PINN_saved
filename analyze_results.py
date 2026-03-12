import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

# --- 1. 参数配置 ---
# 使用字典来管理所有需要对比的实验
# 键 (key) 是实验的名称（会显示在图例中），值 (value) 是实验结果所在的路径
EXPERIMENTS = {
    'Gib_multi': './Experiments/Gib_multi',
    'Gib_multi_ID': './Experiments/Gib_multi_ID'
}

# 要分析的CSV文件名列表（假设每个实验目录下的文件名都相同）
CSV_FILES = ['csv1.csv', 'csv2.csv', 'csv3.csv']

# 绘图时的数据采样频率（每隔多少个epoch取一个点）
SAMPLING_RATE = 50

# --- 2. 封装数据处理函数 ---
def process_experiment_data(exp_path, csv_files):
    """
    读取指定路径下的多个CSV文件，计算loss的均值和标准差。
    
    Args:
        exp_path (str): 实验数据的根目录.
        csv_files (list): 需要处理的csv文件名列表.
        
    Returns:
        pandas.DataFrame: 包含均值和标准差的汇总数据帧，如果出错则返回None.
    """
    all_losses = []
    print(f"\n--- 正在处理实验: {os.path.basename(exp_path)} ---")
    
    for i, filename in enumerate(csv_files):
        file_path = os.path.join(exp_path, filename)
        try:
            df = pd.read_csv(file_path, on_bad_lines='skip')
            if 'epoch' in df.columns and 'loss' in df.columns:
                
                # --- BUG修复代码 开始 ---
                # 强制将 'loss' 列转换为数字类型。
                # errors='coerce' 会将任何无法转换的值（如文本）变为 NaN (Not a Number)。
                df['loss'] = pd.to_numeric(df['loss'], errors='coerce')
                
                # 删除转换后包含无效值 (NaN) 的行，确保数据纯净，避免计算错误。
                df.dropna(subset=['loss'], inplace=True)
                # --- BUG修复代码 结束 ---

                df_processed = df[['epoch', 'loss']].rename(columns={'loss': f'loss_run_{i+1}'}).set_index('epoch')
                all_losses.append(df_processed)
                print(f"  成功读取并转换: {filename}")
            else:
                print(f"  警告: 文件 {filename} 缺少 'epoch' 或 'loss' 列，已跳过。")
        except FileNotFoundError:
            print(f"  错误: 未找到文件 {file_path}。")
        except Exception as e:
            print(f"  读取文件 {file_path} 时发生错误: {e}")

    if not all_losses:
        print(f"--- 实验 {os.path.basename(exp_path)} 未能读取任何有效数据 ---")
        return None

    # 合并所有数据帧
    merged_df = pd.concat(all_losses, axis=1)
    
    # 计算均值和标准差
    merged_df['loss_mean'] = merged_df.filter(like='loss_run_').mean(axis=1)
    merged_df['loss_std'] = merged_df.filter(like='loss_run_').std(axis=1)
    
    # 将NaN值填充为0
    merged_df = merged_df.fillna(0)
    
    # 保存统计结果到各自的目录
    summary_filename = os.path.join(exp_path, 'loss_summary.csv')
    merged_df[['loss_mean', 'loss_std']].to_csv(summary_filename)
    print(f"  已将统计结果保存至: {summary_filename}")
    
    return merged_df[['loss_mean', 'loss_std']]

# --- 3. 主流程：处理所有实验 ---
results_data = {}
for exp_name, exp_path in EXPERIMENTS.items():
    summary_df = process_experiment_data(exp_path, CSV_FILES)
    if summary_df is not None:
        results_data[exp_name] = summary_df

# --- 4. 数据可视化：绘制对比图表 ---
if not results_data:
    print("\n没有可供可视化的数据，程序已终止。")
    exit()

print("\n--- 正在生成对比图表 ---")

plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(14, 9))
colors = plt.cm.viridis(np.linspace(0, 1, len(results_data))) # 自动生成一组颜色

# 循环绘制每个实验的结果
for i, (exp_name, df) in enumerate(results_data.items()):
    # 采样
    sampled_df = df.iloc[::SAMPLING_RATE, :]
    epochs = sampled_df.index
    mean_loss = sampled_df['loss_mean']
    std_loss = sampled_df['loss_std']
    
    # 绘制均值折线
    ax.plot(epochs, mean_loss, color=colors[i], lw=2, label=exp_name)
    
    # 填充误差带
    ax.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss, color=colors[i], alpha=0.2)

# --- 5. 设置图表样式并保存 ---
ax.set_title('Training Loss Comparison', fontsize=18)
ax.set_xlabel('Epoch', fontsize=14)
ax.set_ylabel('Loss (log scale)', fontsize=14)
ax.set_yscale('log')
ax.legend(fontsize=12, title='Experiments')
ax.grid(True, which="both", ls="--")

# 将最终的对比图表保存在上一级目录
comparison_plot_filename = os.path.join('./Experiments/', 'loss_comparison.png')
plt.savefig(comparison_plot_filename, dpi=300, bbox_inches='tight')

print(f"\n对比图表已成功生成并保存至: {comparison_plot_filename}")
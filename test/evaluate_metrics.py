# 文件: test/evaluate_metrics.py (最终完整版 - 遵循最新指示)
# 大表的各项指标计算
import numpy as np
import pandas as pd
import trimesh

# =================================================================
# --- 核心指标计算函数 ---
# =================================================================

def calculate_path_length(path):
    """
    指标2: Path Length
    计算路径的总长度 (单位: 米)。
    """
    if path is None or len(path) < 2:
        return 0.0
    distances = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return np.sum(distances)

def calculate_smoothness(path):
    """
    指标5: Smoothness
    计算路径的平滑度，定义为平均转弯角度 (单位: 弧度)。
    值越小越平滑。
    """
    if path is None or len(path) < 3:
        return 0.0  # 少于3个点，无法形成拐角
    
    vectors = np.diff(path, axis=0)
    vectors_norm = vectors / (np.linalg.norm(vectors, axis=1)[:, np.newaxis] + 1e-9)
    dot_products = np.clip(np.sum(vectors_norm[:-1] * vectors_norm[1:], axis=1), -1.0, 1.0)
    
    angles = np.arccos(dot_products)
    num_turns = len(angles)
    
    # 平均转弯角度 = 总转弯角度 / 转弯次数
    return np.sum(angles) / num_turns if num_turns > 0 else 0.0

def calculate_safety_margin(path, mesh_obstacle, samples_per_segment=5):
    """
    指标6: Safety Margin
    计算路径距离障碍物的最小安全距离。
    !! 注意：这个函数应该在主实验循环中被调用 !!
    """
    if path is None or len(path) < 2:
        return 0.0

    all_sample_points = []
    # 在路径的每条线段上进行采样，以检查路径的连续安全性
    for i in range(len(path) - 1):
        start_node = path[i]
        end_node = path[i+1]
        segment_points = np.linspace(start_node, end_node, samples_per_segment)
        all_sample_points.extend(segment_points)
    
    if not all_sample_points:
        return 0.0

    # 使用 trimesh 计算所有采样点到网格的最近距离
    _, distances, _ = trimesh.proximity.closest_point(mesh_obstacle, all_sample_points)
    
    # 返回所有距离中的最小值
    return np.min(distances)

# =================================================================
# --- 主分析函数 ---
# =================================================================

def analyze_and_save_results(log_filepath, output_txt_filepath, training_time=None):
    """
    从CSV日志文件读取数据，根据最新定义计算统计指标，并保存到文本文件。
    """
    try:
        df = pd.read_csv(log_filepath)
    except FileNotFoundError:
        print(f"错误: 找不到日志文件 {log_filepath}")
        return

    # 指标1: Success Rate (新定义)
    # 成功条件：路径找到 (success == True) 并且 规划时间 < 15秒
    successful_trials = df[(df['success'] == True) & (df['planning_time'] < 15.0)]
    
    success_rate = (len(successful_trials) / len(df)) * 100 if len(df) > 0 else 0

    # 准备写入文件的内容
    output_lines = []
    output_lines.append("--- 评估指标结果 ---")
    output_lines.append(f"Total Trials: {len(df)}, Successful (time < 15s): {len(successful_trials)}")
    output_lines.append(f"Success Rate (%): {success_rate:.2f}")

    # 指标4: Training Time (如果有提供)
    if training_time is not None:
        output_lines.append(f"Training Time (hr): {training_time:.2f}")

    # 只有在有成功案例时才计算其他指标
    if not successful_trials.empty:
        # 指标2: Path Length
        path_length_mean = successful_trials['path_length'].mean()
        path_length_std = successful_trials['path_length'].std()
        output_lines.append(f"Path Length (m): {path_length_mean:.2f} ± {path_length_std:.2f}")

        # 指标3: Planning Time
        planning_time_mean = successful_trials['planning_time'].mean()
        planning_time_std = successful_trials['planning_time'].std()
        output_lines.append(f"Planning Time (s): {planning_time_mean:.2f} ± {planning_time_std:.2f}")

        # 指标5: Smoothness
        smoothness_mean = successful_trials['smoothness'].mean()
        smoothness_std = successful_trials['smoothness'].std()
        output_lines.append(f"Smoothness (avg_turn_rad): {smoothness_mean:.2f} ± {smoothness_std:.2f}")
        
        # 指标6: Safety Margin
        # !! 确保您的CSV文件中包含了 'safety_margin' 这一列 !!
        if 'safety_margin' in successful_trials.columns:
            safety_margin_mean = successful_trials['safety_margin'].mean()
            safety_margin_std = successful_trials['safety_margin'].std()
            output_lines.append(f"Safety Margin (m): {safety_margin_mean:.2f} ± {safety_margin_std:.2f}")
        else:
            output_lines.append("Safety Margin (m): Not found in log file.")

    output_lines.append("--------------------")
    
    # 打印到控制台
    for line in output_lines:
        print(line)
        
    # 保存到文件
    with open(output_txt_filepath, 'w') as f:
        for line in output_lines:
            f.write(line + '\n')
    print(f"\n结果已保存到: {output_txt_filepath}")
# 只合并 不归一化 看看能不能占满
# 替代merge_and_normalize.py
# 导入所需的库
import igl  # 用于读写3D网格文件
import numpy as np  # 用于进行数值计算，特别是数组操作
import os  # 用于处理文件和目录路径

# --- 用户配置区域 ---

# 1. 输入文件列表：定义所有需要合并的原始.obj模型文件路径
INPUT_FILES = [
    './datasets/gibson/0/mesh_z_up.obj', 
    # 可在此处添加更多文件路径，例如：
    # './path/to/your/model_1.obj',
    # './path/to/your/model_2.obj',
]

# 2. 输出文件路径：定义合并后，最终输出的单个.obj文件路径
OUTPUT_FILE = './datasets/gibson/my_merged_scene.obj' 

# --- 功能实现 ---

def merge_models():
    """
    加载多个.obj文件，并将它们的几何体合并成一个单一的网格，
    然后将结果直接保存为单个.obj文件，不进行任何归一化处理。
    """
    all_vertices = []  # 用于存储所有模型的顶点数据
    all_faces = []     # 用于存储所有模型的面片数据
    
    print("--- 开始加载并合并模型... ---")
    
    current_vertex_offset = 0  # 初始化顶点索引的偏移量
    
    # 遍历输入文件列表，逐一加载和处理模型
    for file_path in INPUT_FILES:
        # 检查文件是否存在，避免因路径错误导致程序中断
        if not os.path.exists(file_path):
            print(f"警告: 找不到文件 {file_path}，已跳过。")
            continue
        
        # 使用igl库读取模型的顶点(v)和面片(f)数据
        v, f = igl.read_triangle_mesh(file_path)
        
        # 将当前模型的顶点列表添加到总列表中
        all_vertices.append(v)
        
        # 将当前模型的面片索引加上偏移量后，再添加到总列表中
        # 这是合并操作的关键，确保面片能正确引用合并后的大顶点列表中的顶点
        all_faces.append(f + current_vertex_offset)
        
        # 更新偏移量，为下一个模型做准备
        current_vertex_offset += v.shape[0]
        
        print(f"成功加载并处理: {os.path.basename(file_path)}")

    # 如果没有成功加载任何模型，则终止程序
    if not all_vertices:
        print("错误: 没有加载到任何有效的模型，程序退出。")
        return

    # 使用numpy的vstack将列表中的所有数组垂直堆叠成一个大数组
    combined_vertices = np.vstack(all_vertices)
    combined_faces = np.vstack(all_faces)
    
    print(f"\n--- 合并完成！总顶点数: {len(combined_vertices)}, 总面片数: {len(combined_faces)} ---")

    # --- 保存最终的场景文件 ---
    
    # 获取输出文件的目录路径
    output_dir = os.path.dirname(OUTPUT_FILE)
    # 如果输出目录不存在，则创建它
    if not os.path.exists(output_dir) and output_dir != '':
        os.makedirs(output_dir)
        
    # 使用igl将合并后的原始顶点和面片数据写入到新的.obj文件
    igl.write_triangle_mesh(OUTPUT_FILE, combined_vertices, combined_faces)
    
    print(f"\n--- 成功！已将合并后的场景保存到: {OUTPUT_FILE} ---")


# 当该脚本作为主程序运行时，调用主函数
if __name__ == '__main__':
    merge_models()
#改为为predrnn项目的128*128
import cv2
import os
import numpy as np

# --- 1. 定义文件夹路径 ---
# 源文件夹，存放待处理的图片
source_folder = 'input_images'
# 目标文件夹，用于保存处理好的图片
destination_folder = 'processed_images_128x128'

# --- 2. 创建目标文件夹 ---
# 确保目标文件夹存在，如果不存在则创建它
os.makedirs(destination_folder, exist_ok=True)

# --- 3. 定义图像处理函数 ---
def process_image(image_path):
    """
    加载一张图片，执行裁剪、变方、缩放处理流程。
    返回处理后的64x64图像。
    """
    # 读取图像
    image = cv2.imread(image_path)
    # 检查图像是否成功加载
    if image is None:
        print(f"警告：无法读取图像文件 {image_path}，已跳过。")
        return None

    # (步骤A) 裁剪非数据区域 (坐标轴、颜色条等)
    # 这些坐标是根据您之前提供的图像估算的，如果布局不同可能需要调整
    y_start, y_end = 28, 390
    x_start, x_end = 88, 463
    # 增加一个边界检查，防止因图像尺寸不同而出错
    h_img, w_img, _ = image.shape
    if y_end > h_img or x_end > w_img:
        print(f"警告: 图像 {os.path.basename(image_path)} 尺寸过小，无法按预设坐标裁剪，已跳过。")
        return None
    cropped_data_area = image[y_start:y_end, x_start:x_end]

    # (步骤B) 中心裁剪为正方形
    height, width, _ = cropped_data_area.shape
    if width > height:
        diff = width - height
        crop_start = diff // 2
        crop_end = width - (diff - crop_start)
        squared_image = cropped_data_area[:, crop_start:crop_end]
    else:
        diff = height - width
        crop_start = diff // 2
        crop_end = height - (diff - crop_start)
        squared_image = cropped_data_area[crop_start:crop_end, :]
    
    # (步骤C) 缩放至 64x64 (使用推荐的区域插值方法)
    target_size = (128, 128)
    resized_image = cv2.resize(squared_image, target_size, interpolation=cv2.INTER_AREA)
    
    return resized_image

# --- 4. 遍历源文件夹并处理所有图片 ---
print(f"开始处理文件夹 '{source_folder}' 中的图片...")

# 获取源文件夹中所有文件的列表
try:
    file_list = os.listdir(source_folder)
except FileNotFoundError:
    print(f"错误：源文件夹 '{source_folder}' 不存在。请创建该文件夹并放入图片。")
    exit()

# 定义支持的图片文件扩展名
supported_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')

# 记录成功处理的文件数量
processed_count = 0

for filename in file_list:
    # 检查文件是否是支持的图片格式
    if filename.lower().endswith(supported_extensions):
        # 构建完整的源文件路径和目标文件路径
        source_path = os.path.join(source_folder, filename)
        destination_path = os.path.join(destination_folder, filename)
        
        # 调用函数处理图片
        final_image = process_image(source_path)
        
        # 如果处理成功，则保存图片
        if final_image is not None:
            cv2.imwrite(destination_path, final_image)
            print(f"  - 处理完成: {filename} -> 已保存至 '{destination_folder}'")
            processed_count += 1

print(f"\n批量处理完成！共处理了 {processed_count} 张图片。")
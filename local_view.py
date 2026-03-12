#想看open3d
import open3d as o3d
import numpy as np
import os

# --- 辅助函数：画轨迹 ---
def create_path_visual(path_points, radius=0.1, color=[1, 0, 0]):
    if path_points is None or len(path_points) < 2:
        return []
    geometries = []
    # 画圆柱
    for i in range(len(path_points) - 1):
        p_start, p_end = path_points[i], path_points[i+1]
        direction = p_end - p_start
        length = np.linalg.norm(direction)
        if length < 1e-6: continue
        direction /= length
        
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length)
        
        z_axis = np.array([0, 0, 1])
        if np.allclose(z_axis, direction):
            pass # 已经对齐
        elif np.allclose(z_axis, -direction):
            cylinder.rotate(cylinder.get_rotation_matrix_from_xyz((np.pi, 0, 0)), center=(0,0,0))
        else:
            rotation_axis = np.cross(z_axis, direction)
            angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
            rotation_matrix = cylinder.get_rotation_matrix_from_axis_angle(rotation_axis * angle)
            cylinder.rotate(rotation_matrix, center=(0, 0, 0))
        
        cylinder.translate((p_start + p_end) / 2)
        cylinder.paint_uniform_color(color)
        geometries.append(cylinder)
    
    # 画关节球
    for point in path_points:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        sphere.translate(point)
        sphere.paint_uniform_color(color)
        geometries.append(sphere)
    return geometries

# --- 主程序 ---
def main():
    # 1. 设置文件名 (确保这些文件在你本地 Mac 的同一个文件夹里)
    csv_file = "output_paths/sim_scene_0_path.csv"       # 你下载的轨迹文件
    mesh_file = "datasets/gibson/0/mesh_z_up_scaled.off"      # 你下载的模型文件

    if not os.path.exists(csv_file) or not os.path.exists(mesh_file):
        print("错误：请确保 csv 和 off 文件都在当前目录下！")
        return

    # 2. 读取并处理场景模型
    print(f"正在加载场景: {mesh_file}")
    mesh = o3d.io.read_triangle_mesh(mesh_file)
    mesh.scale(20, center=(0,0,0)) # 注意：你的原代码里有 scale 20，这里要保持一致
    mesh.compute_vertex_normals()

    # 3. 读取轨迹 CSV
    print(f"正在加载轨迹: {csv_file}")
    try:
        path_xyz = np.loadtxt(csv_file, delimiter=',', skiprows=1) # 跳过表头
    except Exception as e:
        print(f"读取 CSV 失败: {e}")
        return

    # 4. 生成可视化几何体
    path_geometries = create_path_visual(path_xyz, radius=0.1, color=[0.2, 0.6, 1.0])
    
    # 起点和终点
    start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2).translate(path_xyz[0]).paint_uniform_color([0.2, 0.2, 0.2])
    goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2).translate(path_xyz[-1]).paint_uniform_color([0.9, 0.9, 0.1])

    # 5. 显示
    print("正在打开可视化窗口 (MacBook)...")
    o3d.visualization.draw_geometries(
        [mesh, start_sphere, goal_sphere] + path_geometries,
        window_name="Local Visualization",
        width=1200, height=800,
        left=50, top=50
    )

if __name__ == "__main__":
    main()
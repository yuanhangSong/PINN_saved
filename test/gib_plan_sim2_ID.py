# sim
# start_goal = np.array([[6,-1,6,2,7,2.5]])
# womodel.load('./Experiments/Gib_multi/Model_Epoch_08600_ValLoss_7.122686e-02.pt')
# 保存单条csv轨迹
# sim的改了
import sys
import os
import torch
from torch.autograd import Variable
import numpy as np
from timeit import default_timer as timer
import igl
import open3d as o3d

# --- 路径设置 ---
sys.path.append('.')
from models import model_res_sigmoid_multi as md


# =================================================================
# --- [核心修改 1] 替换为新的可视化辅助函数 ---
# =================================================================
def create_path_visual(path_points, radius=0.1, color=[1, 0, 0]):
    """
    根据给定的路径点生成一个由圆柱体和球体关节组成的、无断点的加粗轨迹。
    (此函数版本与 visualize_all_paths.py 保持一致)
    """
    if path_points is None or len(path_points) < 2:
        return []
    
    geometries = []
    
    # 1. 创建圆柱体连接线段
    for i in range(len(path_points) - 1):
        p_start, p_end = path_points[i], path_points[i+1]
        direction = p_end - p_start
        length = np.linalg.norm(direction)
        if length < 1e-6: continue
        direction /= length
        
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length)
        
        z_axis = np.array([0, 0, 1])
        rotation_axis = np.cross(z_axis, direction)
        angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        
        if np.allclose(np.abs(np.dot(z_axis, direction)), 1.0):
             if direction[2] < 0:
                  rotation_matrix = cylinder.get_rotation_matrix_from_xyz((np.pi, 0, 0))
                  cylinder.rotate(rotation_matrix, center=(0, 0, 0))
        else:
            rotation_vector = rotation_axis * angle
            rotation_matrix = cylinder.get_rotation_matrix_from_axis_angle(rotation_vector)
            cylinder.rotate(rotation_matrix, center=(0, 0, 0))
        
        cylinder.translate((p_start + p_end) / 2)
        cylinder.paint_uniform_color(color)
        geometries.append(cylinder)
        
    # 2. 在每个路径连接点添加球体作为“关节”
    for point in path_points:
        joint_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        joint_sphere.translate(point)
        joint_sphere.paint_uniform_color(color)
        geometries.append(joint_sphere)
        
    return geometries


# --- 模型加载 ---
#modelPath = './Experiments/Gib_multi_sim_ID'
#modelPath = './Experiments/Gib_multi'
modelPath = './Experiments/Gib_multi_ID'

#dataPath = './datasets/gibson/'
dataPath = './datasets/gibson_ID/'
womodel = md.Model(modelPath, dataPath, 3, 2, device='cuda')
womodel.load('./Experiments/Gib_multi_ID/Model_Epoch_10000_ValLoss_1.238972e-01.pt')
womodel.network.eval()
    
gib_id = 0
v, f = igl.read_triangle_mesh(f"datasets/gibson_ID/{gib_id}/mesh_z_up_scaled.off")        
print(f"加载场景: gibson/{gib_id}")

vertices = torch.tensor(v*20, dtype=torch.float32, device='cuda')
faces = torch.tensor(f, dtype=torch.long, device='cuda')
triangles = vertices[faces].unsqueeze(dim=0)

B = np.load(f"datasets/gibson_ID/{gib_id}/B.npy")
B = Variable(torch.Tensor(B)).to('cuda')


# --- 规划循环 ---
for ii in range(1): # 只运行一次以获取最终路径用于可视化和保存
    #start_goal = np.array([[6,-1,6,-10,11,-10]])
    #start_goal = np.array([[6,7,7,-4,-13,-2]])
    #start_goal = np.array([[4,5,7,-4,-7,-2]])#(6, -1, 6), (2, 7, 2.5)
    #start_goal = np.array([[-4,-7,-2,4,5,7]])#(-2.5, -3.5, -3), 'goal': (7, 7, 2.5)
    #start_goal = np.array([[-2.5,-3.5,-3,7,7,2.5]])
    #start_goal = np.array([[-4.5,-2.5,-3,2,11,2.5]])
    start_goal = np.array([[-6,-7,-6,2,7,-2.5]])
    
    
    #start_goal = np.array([[0,5,1,5,-7,6]])
    
    XP = Variable(torch.Tensor(start_goal)).to('cuda')
    XP = XP/20.0

    dis = torch.norm(XP[:,3:6]-XP[:,0:3])
    start_time = timer()

    point0 = [XP[:,0:3].clone()]
    point1 = [XP[:,3:6].clone()]
    
    iter_count = 0
    while dis > 0.06:
        gradient = womodel.Gradient(XP.clone(), B)
        XP = XP + 0.03 * gradient
        dis = torch.norm(XP[:,3:6]-XP[:,0:3])
        point0.append(XP[:,0:3].clone())
        point1.append(XP[:,3:6].clone())
        iter_count += 1
        if iter_count > 500:
            print("规划失败: 超过最大迭代次数。")
            break
    
    end_time = timer()
    print(f"规划用时: {end_time - start_time:.4f} 秒")

point1.reverse()
path_tensor = torch.cat(point0 + point1)
path_xyz = path_tensor.to('cpu').data.numpy() * 20.0


# --- [核心修改 2] 保存轨迹到CSV文件 ---
if path_xyz is not None and len(path_xyz) > 0:
    # 创建用于存放路径的文件夹
    output_path_dir = "output_paths"
    os.makedirs(output_path_dir, exist_ok=True)
    
    # 定义CSV文件名
    csv_filename = os.path.join(output_path_dir, f"sim_scene_{gib_id}_path.csv")
    
    # 保存文件
    np.savetxt(csv_filename, path_xyz, delimiter=',', header='x,y,z', comments='')
    print(f"轨迹已成功保存到: {csv_filename}")
else:
    print("未生成有效路径，不保存CSV文件。")


# --- [核心修改 3] 更新可视化流程 ---
# 加载环境模型
mesh = o3d.io.read_triangle_mesh(f"datasets/gibson_ID/{gib_id}/mesh_z_up_scaled.off")
mesh.scale(20, center=(0,0,0))
mesh.compute_vertex_normals()

# 调用新的函数生成美化后的轨迹
path_tube_mesh_list = create_path_visual(path_xyz, radius=0.1, color=[0.2, 0.6, 1.0]) # 天蓝色

# 添加起点和终点标记
start_point, end_point = start_goal[0, :3], start_goal[0, 3:]
start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2).translate(start_point).paint_uniform_color([0.2, 0.2, 0.2])#黑
goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2).translate(end_point).paint_uniform_color([0.9, 0.9, 0.1])#黄

# 准备要绘制的所有几何体
geometries_to_draw = [mesh, start_sphere, goal_sphere] + path_tube_mesh_list

# 设置白色背景并运行可视化
print("正在打开可视化窗口...")
vis = o3d.visualization.Visualizer()
vis.create_window(window_name="Sim Scene Path Visualization", width=1600, height=900)
opt = vis.get_render_option()
opt.background_color = np.asarray([1.0, 1.0, 1.0])

for geom in geometries_to_draw:
    vis.add_geometry(geom)

vis.run()
vis.destroy_window()
#野外 天蓝色
# start_goal = np.array([[-3,-5,6,5,5.5,2.5]])
# womodel.load('./Experiments/Gib_multi_c3d/Model_Epoch_07900_ValLoss_4.329866e-02.pt')

import sys

sys.path.append('.')
from models import model_res_sigmoid_multi as md
import torch
import os 
import numpy as np
import matplotlib.pylab as plt
import torch
from torch import Tensor
from torch.autograd import Variable, grad

from timeit import default_timer as timer
import math
import igl
import open3d as o3d


def create_path_tube(path_points, radius=0.1, color=[1, 0, 0]):
    """
    根据给定的路径点生成一个实体管道网格模型。

    Args:
        path_points (np.ndarray): 路径点的Numpy数组，形状为 (N, 3)。
        radius (float): 管道的半径。
        color (list): 管道的RGB颜色。

    Returns:
        o3d.geometry.TriangleMesh: 代表轨迹的组合网格模型。
    """
    
    # 初始化一个空的网格对象，用于组合所有几何体
    path_mesh = o3d.geometry.TriangleMesh()
    
    # 检查路径点是否足够生成管道
    if len(path_points) < 2:
        return path_mesh

    # 1. 在每个路径点上创建小球体，以确保连接处平滑
    for point in path_points:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        sphere.translate(point)
        path_mesh += sphere

    # 2. 在每两个连续点之间创建圆柱体
    for i in range(len(path_points) - 1):
        p1 = path_points[i]
        p2 = path_points[i+1]
        
        # 计算圆柱体的高度和方向
        direction = p2 - p1
        height = np.linalg.norm(direction)
        if height == 0:
            continue
        
        # 创建一个标准圆柱体（沿Z轴）
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height)

        # 计算旋转以对齐圆柱体和两点间的方向
        # 这是通过找到Z轴和目标方向向量之间的旋转矩阵实现的
        z_axis = np.array([0, 0, 1])
        rotation_axis = np.cross(z_axis, direction)
        # 检查向量是否平行
        if np.linalg.norm(rotation_axis) != 0:
            rotation_angle = np.arccos(np.dot(z_axis, direction) / height)
            rotation_matrix = cylinder.get_rotation_matrix_from_axis_angle(rotation_axis * rotation_angle)
            cylinder.rotate(rotation_matrix, center=(0, 0, 0))
        # 如果方向与Z轴相反
        elif np.dot(z_axis, direction) < 0:
             cylinder.rotate(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]), center=(0,0,0))


        # 将圆柱体移动到两点的中点位置
        mid_point = (p1 + p2) / 2
        cylinder.translate(mid_point)

        # 将生成的圆柱体添加到总网格中
        path_mesh += cylinder

    # 3. 为最终的管道模型上色
    path_mesh.paint_uniform_color(color)
    path_mesh.compute_vertex_normals()

    return path_mesh


modelPath = './Experiments/Gib'

dataPath = './datasets/gibson_c3d/'
womodel    = md.Model(modelPath, dataPath, 3, 2, device='cuda')


#womodel.load('./Experiments/Gib_multi/Model_Epoch_10000_ValLoss_1.221157e-01.pt')#
womodel.load('./Experiments/Gib_multi_c3d/Model_Epoch_07900_ValLoss_4.329866e-02.pt')
womodel.network.eval()
    
max_x = 0
max_y = 0
max_z = 0
#for gib_id in range(2):
gib_id = 0
v, f = igl.read_triangle_mesh("datasets/gibson_c3d/"+str(gib_id)+"/mesh_z_up_scaled.off")        
print(gib_id)

vertices=v*20
faces=f

vertices = torch.tensor(vertices, dtype=torch.float32, device='cuda')
faces = torch.tensor(faces, dtype=torch.long, device='cuda')
triangles = vertices[faces].unsqueeze(dim=0)

B = np.load("datasets/gibson_c3d/"+str(gib_id)+"/B.npy")
B = Variable(Tensor(B)).to('cuda')


for ii in range(5):
    #start_goal = np.array([[-6,-7,-6,2,7,-2.5]])
    start_goal = np.array([[-3,-5,6,5,5.5,2.5]])
    XP=start_goal
    XP = Variable(Tensor(XP)).to('cuda')
    XP=XP/20.0

    dis=torch.norm(XP[:,3:6]-XP[:,0:3])


    start = timer()

    point0=[]
    point1=[]

    point0.append(XP[:,0:3].clone())
    point1.append(XP[:,3:6].clone())
    #print(id)

    iter=0
    while dis>0.06:
        gradient = womodel.Gradient(XP.clone(), B)
   
        XP = XP + 0.03 * gradient
        dis=torch.norm(XP[:,3:6]-XP[:,0:3])
        #print(XP)
        point0.append(XP[:,0:3].clone())
        point1.append(XP[:,3:6].clone())
        iter=iter+1
        if(iter>500):
            break
    #point0.append(p[:,3:6][0])

    end = timer()
    print("plan",end - start)
point1.reverse()
point=point0+point1

xyz= torch.cat(point).to('cpu').data.numpy()#np.asarray(point)

xyz=20*xyz

# --- 核心改动：用我们新的函数替换原来的点云 ---
# 旧代码:
# pcd = o3d.geometry.PointCloud()
# pcd.points = o3d.utility.Vector3dVector(xyz)

# 新代码:
# 调用函数，生成管道模型，半径设为0.2，颜色为天蓝色
path_tube_mesh = create_path_tube(xyz, radius=0.1, color=[0.2, 0.6, 1.0])


mesh = o3d.io.read_triangle_mesh("datasets/gibson_c3d/"+str(gib_id)+"/mesh_z_up_scaled.off")
        
mesh.scale(20, center=(0,0,0))

mesh.compute_vertex_normals()

# 在可视化时，传入新生成的管道模型
#o3d.visualization.draw_geometries([mesh, path_tube_mesh])
# --- 新的代码块：用于设置白色背景 ---
# 1. 创建一个可视化器对象
vis = o3d.visualization.Visualizer()
vis.create_window()

# 2. 获取渲染选项并设置背景颜色为白色
opt = vis.get_render_option()
opt.background_color = np.asarray([1.0, 1.0, 1.0]) # RGB, [1,1,1] 为白色

# 3. 将您的几何模型添加到可视化器中
vis.add_geometry(mesh)
vis.add_geometry(path_tube_mesh)

# 4. 运行可视化器
vis.run()

# 5. 关闭窗口后，销毁可视化器对象
vis.destroy_window()
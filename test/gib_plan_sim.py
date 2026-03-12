import sys

# 保持原有的import和路径设置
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
# 引入 open3d 用于可视化
import open3d as o3d
# [第一步] 将此函数粘贴到 gib_plan_sim.py 的 import 部分之后
def create_path_tube(path_points, radius=0.1, color=[1, 0, 0]):
    """
    根据给定的路径点生成一个实体管道网格模型。
    """
    path_mesh = o3d.geometry.TriangleMesh()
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
        
        direction = p2 - p1
        height = np.linalg.norm(direction)
        if height < 1e-6:
            continue
        
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height)

        z_axis = np.array([0, 0, 1])
        direction_norm = direction / height
        rotation_axis = np.cross(z_axis, direction_norm)
        
        if np.linalg.norm(rotation_axis) < 1e-6:
            # 如果方向与Z轴平行或反平行
            if np.dot(z_axis, direction_norm) < 0:
                 # 反平行，绕X轴旋转180度
                 R = cylinder.get_rotation_matrix_from_xyz((np.pi, 0, 0))
                 cylinder.rotate(R, center=(0,0,0))
        else:
            rotation_angle = np.arccos(np.dot(z_axis, direction_norm))
            R = cylinder.get_rotation_matrix_from_axis_angle(rotation_axis * rotation_angle)
            cylinder.rotate(R, center=(0, 0, 0))

        mid_point = (p1 + p2) / 2
        cylinder.translate(mid_point)

        path_mesh += cylinder

    # 3. 为最终的管道模型上色
    path_mesh.paint_uniform_color(color)
    path_mesh.compute_vertex_normals()

    return path_mesh

# =================================================================
# --- 模型加载和数据准备 (此部分完全保持不变) ---
# =================================================================

modelPath = './Experiments/Gib_multi_sim'
#modelPath = './Experiments/c3d02'#方块
#modelPath = './Experiments/Gib_multi_c3d'#wilds

dataPath = './datasets/sim/'
#dataPath = './datasets/c3d02/'
#dataPath = './datasets/gibson_c3d/'#wilds

womodel    = md.Model(modelPath, dataPath, 3, 2, device='cuda')


womodel.load('./Experiments/Gib_multi_sim/Model_Epoch_00400_ValLoss_3.699067e-03.pt')
#womodel.load('./Experiments/c3d02/Model_Epoch_04500_ValLoss_7.951899e-03.pt')#方块
#womodel.load('./Experiments/Gib_multi_c3d/Model_Epoch_07900_ValLoss_4.329866e-02.pt')#wilds
womodel.network.eval()
    
max_x = 0
max_y = 0
max_z = 0

gib_id = 0
v, f = igl.read_triangle_mesh("datasets/sim/"+str(gib_id)+"/mesh_z_up_scaled.off")
#v, f = igl.read_triangle_mesh("datasets/c3d02/"+str(gib_id)+"/mesh_z_up_scaled.off")        
#v, f = igl.read_triangle_mesh("datasets/gibson_c3d/"+str(gib_id)+"/mesh_z_up_scaled.off") 
print(gib_id)

vertices=v*20
faces=f

vertices = torch.tensor(vertices, dtype=torch.float32, device='cuda')
faces = torch.tensor(faces, dtype=torch.long, device='cuda')
triangles = vertices[faces].unsqueeze(dim=0)

B = np.load("datasets/sim/"+str(gib_id)+"/B.npy")
#B = np.load("datasets/c3d02/"+str(gib_id)+"/B.npy")
#B = np.load("datasets/gibson_c3d/"+str(gib_id)+"/B.npy")

B = Variable(Tensor(B)).to('cuda')

# =================================================================
# --- 路径规划主循环 (此部分完全保持不变) ---
# =================================================================

# 循环5次，但只可视化最后一次的结果 (符合原脚本逻辑)
for ii in range(5):
    # 注意：这里的起点和终点是固定的
    #start_goal = np.array([[-2.5,-3.5,-3,7,7,2.5]])# gibson1
    start_goal = np.array([[6,-1,6,-10,11,-10]])#gibson2
    
    #start_goal = np.array([[-4.5,-1.5,-3,7,7,2.5]])#方块1
    #start_goal = np.array([[-8,6,6,0,-4,0]])#方块2
    
    #start_goal = np.array([[-6,-8.5,0,7,7,2.5]])# wilds1
    #start_goal = np.array([[8,-7,0,-1,7,2.5]])# wilds2
    
    
    XP=start_goal
    XP = Variable(Tensor(XP)).to('cuda')
    XP=XP/20.0

    dis=torch.norm(XP[:,3:6]-XP[:,0:3])

    start = timer()

    point0=[]
    point1=[]

    point0.append(XP[:,0:3].clone())
    point1.append(XP[:,3:6].clone())

    iter=0
    while dis>0.06:
        gradient = womodel.Gradient(XP.clone(), B)
   
        XP = XP + 0.03 * gradient
        dis=torch.norm(XP[:,3:6]-XP[:,0:3])
        point0.append(XP[:,0:3].clone())
        point1.append(XP[:,3:6].clone())
        iter=iter+1
        if(iter>500):
            break

    end = timer()
    print(f"第 {ii+1} 次规划用时:", end - start, "秒")

# 路径点合并 (保持不变)
point1.reverse()
point=point0+point1
xyz= torch.cat(point).to('cpu').data.numpy()
xyz=20*xyz

# =================================================================
# --- [核心修改] 新的 Open3D 可视化代码块 ---
# --- (替换了原有的点云可视化) ---
# =================================================================
# [第二步] 用这个代码块替换掉原文件第152行到末尾的全部内容

print("规划完成，正在准备高级可视化...")

# 1. 加载用于可视化的环境模型
mesh_path = "datasets/sim/"+str(gib_id)+"/mesh_z_up_scaled.off"
mesh = o3d.io.read_triangle_mesh(mesh_path)
mesh.scale(20, center=(0,0,0))
mesh.compute_vertex_normals()

# 2. 提取起点和终点坐标用于标记
x_init_test = start_goal[0, :3]
x_goal_test = start_goal[0, 3:]

# 3. 创建一个列表，用于存放所有要可视化的几何体
geometries_to_draw = [mesh]

# 4. 定义颜色和半径
color_start = [30/255, 144/255, 255/255]  # 起点: 鲜艳的蓝色
color_goal = [255/255, 69/255, 0/255]     # 终点: 醒目的橙红色
#color_sky_blue = [0.53, 0.81, 0.92]       # 管道: 天蓝色
color_sky_blue = [0.2, 0.6, 1.0]       # 管道: 天蓝色
pipe_radius = 0.1                         # 管道半径

# 5. [核心改动] 调用函数生成天蓝色管道模型
if xyz is not None and len(xyz) > 1:
    path_tube_mesh = create_path_tube(xyz, radius=pipe_radius, color=color_sky_blue)
    geometries_to_draw.append(path_tube_mesh)

# 6. 创建起点和终点的球体标记 (恢复显示并调整大小)
start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=pipe_radius * 1.5) # 比管道稍大
start_sphere.translate(x_init_test)
start_sphere.paint_uniform_color(color_start)
geometries_to_draw.append(start_sphere)

goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=pipe_radius * 1.5) # 比管道稍大
goal_sphere.translate(x_goal_test)
goal_sphere.paint_uniform_color(color_goal)
geometries_to_draw.append(goal_sphere)

# 7. 可视化所有几何体
o3d.visualization.draw_geometries(
    geometries_to_draw,
    window_name="Gibson Path Planning Visualization"
)
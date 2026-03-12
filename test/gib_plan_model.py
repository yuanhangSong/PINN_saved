#作为一个模板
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

# =================================================================
# --- 模型加载和数据准备 (此部分完全保持不变) ---
# =================================================================

modelPath = './Experiments/Gib'
#modelPath = './Experiments/c3d02'#方块
#modelPath = './Experiments/Gib_multi_c3d'#wilds

dataPath = './datasets/gibson/'
#dataPath = './datasets/c3d02/'
#dataPath = './datasets/gibson_c3d/'#wilds

womodel    = md.Model(modelPath, dataPath, 3, 2, device='cuda')


womodel.load('./Experiments/Gib_multi/Model_Epoch_08600_ValLoss_7.122686e-02.pt')
#womodel.load('./Experiments/c3d02/Model_Epoch_04500_ValLoss_7.951899e-03.pt')#方块
#womodel.load('./Experiments/Gib_multi_c3d/Model_Epoch_07900_ValLoss_4.329866e-02.pt')#wilds
womodel.network.eval()
    
max_x = 0
max_y = 0
max_z = 0

gib_id = 0
v, f = igl.read_triangle_mesh("datasets/gibson/"+str(gib_id)+"/mesh_z_up_scaled.off")
#v, f = igl.read_triangle_mesh("datasets/c3d02/"+str(gib_id)+"/mesh_z_up_scaled.off")        
#v, f = igl.read_triangle_mesh("datasets/gibson_c3d/"+str(gib_id)+"/mesh_z_up_scaled.off") 
print(gib_id)

vertices=v*20
faces=f

vertices = torch.tensor(vertices, dtype=torch.float32, device='cuda')
faces = torch.tensor(faces, dtype=torch.long, device='cuda')
triangles = vertices[faces].unsqueeze(dim=0)

B = np.load("datasets/gibson/"+str(gib_id)+"/B.npy")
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
    start_goal = np.array([[6,-1,6,2,7,-2.5]])#gibson2
    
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
print("规划完成，正在准备高级可视化...")

# 1. 加载用于可视化的环境模型
mesh = o3d.io.read_triangle_mesh("datasets/gibson/"+str(gib_id)+"/mesh_z_up_scaled.off")
#mesh = o3d.io.read_triangle_mesh("datasets/c3d02/"+str(gib_id)+"/mesh_z_up_scaled.off")#方块
#mesh = o3d.io.read_triangle_mesh("datasets/gibson_c3d/"+str(gib_id)+"/mesh_z_up_scaled.off")#wilds

mesh.scale(20, center=(0,0,0))
mesh.compute_vertex_normals()

# 2. 提取起点和终点坐标用于标记
# start_goal 在循环外定义，这里我们直接用它来标记
x_init_test = start_goal[0, :3]
x_goal_test = start_goal[0, 3:]

# 3. 创建一个列表，用于存放所有要可视化的几何体
geometries_to_draw = [mesh]

# 4. 定义颜色方案 (直接使用您选定的高饱和度亮色系)
# 起点: 鲜艳的蓝色
color_start = [30/255, 144/255, 255/255] 
# 终点: 醒目的橙红色
color_goal = [255/255, 69/255, 0/255]     
# 轨迹: 黄绿色
color_path = [173/255, 255/255, 47/255]   

# 5. 创建起点和终点的球体标记
start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.3)
start_sphere.translate(x_init_test)
start_sphere.paint_uniform_color(color_start)
geometries_to_draw.append(start_sphere)

goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.3)
goal_sphere.translate(x_goal_test)
goal_sphere.paint_uniform_color(color_goal)
geometries_to_draw.append(goal_sphere)

# 6. 使用圆柱体序列创建加粗的路径
if xyz is not None and len(xyz) > 1:
    # 定义路径的粗细
    path_radius = 0.05 # 您可以调整这个值来改变粗细
    
    # 遍历路径中的所有线段
    for i in range(len(xyz) - 1):
        p_start = xyz[i]
        p_end = xyz[i+1]
        
        direction = p_end - p_start
        length = np.linalg.norm(direction)
        if length < 1e-6: continue
        direction /= length
        
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=path_radius, height=length)
        
        z_axis = np.array([0, 0, 1])
        rotation_axis = np.cross(z_axis, direction)
        angle = np.arccos(np.dot(z_axis, direction))
        rotation_vector = rotation_axis * angle
        rotation_matrix = cylinder.get_rotation_matrix_from_axis_angle(rotation_vector)
        
        cylinder.rotate(rotation_matrix, center=(0, 0, 0))
        cylinder.translate((p_start + p_end) / 2)
        
        cylinder.paint_uniform_color(color_path)
        geometries_to_draw.append(cylinder)

# 7. 可视化所有几何体
o3d.visualization.draw_geometries(
    geometries_to_draw,
    window_name="Gibson Path Planning Visualization"
)
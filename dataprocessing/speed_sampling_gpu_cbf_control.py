#cbf规划转控制1.24
import os 
import glob
import numpy as np
from timeit import default_timer as timer
import igl
import traceback
import math
import torch
import pytorch_kinematics as pk

import bvh_distance_queries
import math
import matplotlib.pyplot as plt

#计算包围盒8个顶点坐标
def bbox_corner(bbox):
    corner = torch.ones((4,8)).cuda()#4*8张量 [x y z 1]
    iter=0
    for i in range(2):
        for j in range(2):
            for k in range(2):
                corner[0,iter]=bbox[0+i*3]
                corner[1,iter]=bbox[1+j*3]
                corner[2,iter]=bbox[2+k*3]
                iter+=1

    return corner
#构造单位矩阵，理论可用于轴对齐包围盒的轴，但实际并没用bbox数据
def bbox_axis(bbox):
    axis = torch.zeros((3,3)).cuda()
    axis[0,0]=1#bbox[0]-bbox[3]
    axis[1,1]=1#bbox[1]-bbox[4]
    axis[2,2]=1#bbox[2]-bbox[5]

    return axis#输出3*3单位矩阵

def cross_matrix(transform_row):
    #给定一批向量，返回每个向量的“正交基底”矩阵
    matrix = torch.zeros((transform_row.shape[0],3,3)).cuda()
    
    a = transform_row[:,0]
    b = transform_row[:,1]
    c = transform_row[:,2]

    l0 = torch.clamp(torch.sqrt(c**2+b**2), min=1e-6) #用于归一化
    l1 = torch.clamp(torch.sqrt(c**2+a**2), min=1e-6)
    l2 = torch.clamp(torch.sqrt(b**2+a**2), min=1e-6)
    #以下分别构造3个正交方向向量
    matrix[:,0,1] = c/l0
    matrix[:,0,2] = -b/l0
    matrix[:,1,0] = -c/l1
    matrix[:,1,2] = a/l1
    matrix[:,2,0] = b/l2
    matrix[:,2,1] = -a/l2
    return matrix#（N，3，3）每个输入向量生成一个正交矩阵

def separate_axis(transform):
    #对一组变换矩阵，计算每个变换对应的15个轴向
    axis = torch.zeros((transform.shape[0],15,3)).cuda()
    #axis[0,0]=1#bbox[0]-bbox[3]
    #axis[1,1]=1#bbox[1]-bbox[4]
    #axis[2,2]=1#bbox[2]-bbox[5]
    axis[:,0:3,:] = torch.eye(3).cuda()
    axis[:,3:6,:] = transform[:,0:3,0:3]
    axis[:,6:9,:]   = cross_matrix(transform[:,0,0:3])
    axis[:,9:12,:]  = cross_matrix(transform[:,1,0:3])
    axis[:,12:15,:] = cross_matrix(transform[:,2,0:3])

    return axis

def obb_collision(rob_corner, obs_corner, transform, margin):
    #空壳函数，判断两个OBB是否碰撞
    return 0

#机械臂与障碍物的OBB碰撞判定
def arm_obstacle_obb(th_batch, chain, out_path_, margin):
    #判定机械臂姿态下各段OBB与障碍物是否碰撞
    whole_dis = []
    end_dis = []
    batch_size = 2000
    scale = 5.0
    modelPath = './Experiments/UR5_SDF'#arona,bolton,cabin,A_test
#modelPath = './Experiments/Gib_res_changelr_scale'

    dataPath = './datasets/arm/'#Arona,Cabin,Bolton#filePath = './Experiments/Gibson'
    model_list = []
    bbox_list = []
    rob_corner_list = []
    input_file_list = ['upper_arm','forearm','wrist_1','wrist_2','wrist_3']
    for input_file in input_file_list:
        bbox = np.load('./datasets/arm/UR5/meshes/collision/'+input_file+'bbox.npy')
        bbox = torch.tensor(bbox).cuda().float()
        bbox[:3] = bbox[:3] + margin
        bbox[3:] = bbox[3:] - margin
        rob_corner_list.append(bbox_corner(bbox))
    #hard code bbox of obs, can be further accelerated by BVH
    #障碍物包围盒（写死的一个AABB）
    bbox = torch.tensor([0.7,-0.5,1.0,-0.6,-0.7,-0.7]).cuda().float()#前三个数代表最小边界 后三个代表最大边界 x方向：0.7 -0.6 y方向：-0.5 -0.7 z方向：1.0 -0.7
    obs_points = bbox_corner(bbox)

    batch_size = 50000

    where_list = []
    for batch_id in range(math.floor(th_batch.shape[0]/batch_size)+1):
        if batch_id*batch_size==th_batch.shape[0]:
            break
        #print(batch_id)
        local_th_batch = th_batch[batch_id*batch_size:min((batch_id+1)*batch_size,th_batch.shape[0]),:]
        tg_batch = chain.forward_kinematics(
                    local_th_batch
                    , end_only = False)

        p_list=[]
        iter = 0
        p_size_list = []
        
        where_coll = torch.zeros(local_th_batch.shape[0], dtype=torch.bool).cuda()

        for tg in tg_batch:
            if iter>2:#从第三段起
                m = tg_batch[tg].get_matrix()
                rob_points= m@rob_corner_list[iter-3]
                #print(iter)
                axis = separate_axis(m)
                rob_axis_point = axis@rob_points[:,0:3,:]
                #print(rob_axis_point.shape)
                #print(obs_points.shape)
                obs_axis_point = axis@obs_points[0:3,:]

                rob_axis_point_min,_ = torch.min(rob_axis_point,dim=2)
                rob_axis_point_max,_ = torch.max(rob_axis_point,dim=2)
                
                obs_axis_point_min,_ = torch.min(obs_axis_point,dim=2)
                obs_axis_point_max,_ = torch.max(obs_axis_point,dim=2)
                #分离轴定理判定区间是否重叠
                where0 = rob_axis_point_max<obs_axis_point_min
                where1 = obs_axis_point_max<rob_axis_point_min

                where = torch.cat((where0,where1),dim=1)
                #print(where.shape)
                nonsep = torch.all((where == False),dim=1)
                #print(nonsep.shape)
                combine = torch.cat((nonsep.unsqueeze(1),where_coll.unsqueeze(1)),dim=1)
                where_coll = torch.any(combine == True,dim=1)

                del m
            iter = iter+1
        where_list.append(nonsep)
        #print(where_coll.shape)
    return torch.cat(where_list,0)#返回所有采样结果（True表示碰撞）
#计算机械臂末端与障碍物最近距离
def arm_obstacle_distance(th_batch, chain, out_path_, triangles_obs):
    whole_dis = []
    end_dis = []
    batch_size = 50000#最多5w组姿态
    for batch_id in range(math.floor(th_batch.shape[0]/batch_size)+1):
        if batch_id*batch_size==th_batch.shape[0]:
            break
        #print(batch_id)
        #取关节角
        tg_batch = chain.forward_kinematics(
            th_batch[batch_id*batch_size:
                    min((batch_id+1)*batch_size,th_batch.shape[0]),:]
                    , end_only = False)#link变换

        p_list=[]
        iter = 0
        p_size_list = []
        
        for tg in tg_batch:
            if iter>1:#跳过第一个link
                #print(iter)
                v, f = igl.read_triangle_mesh(out_path_+'/meshes/collision/'+tg+'.obj')
                nv = np.ones((v.shape[0],4))
                #pointsize = pointsize+v.shape[0]
                p_size_list.append(v.shape[0])
                nv[:,:3]=v
                m = tg_batch[tg].get_matrix()
                #print(m.shape)
                t=torch.from_numpy(nv).float().cuda()
                p=torch.matmul(m[:],t.T)
                #p=p.cpu().numpy()
                p = torch.permute(p, (0, 2, 1)).contiguous()
                #p=np.transpose(p,(0,2,1))
                p_list.append(p)
                del m,p,t,nv, v
            iter = iter+1
        pointsize = sum(p_size_list)
        #print(pointsize)
        #p = np.concatenate(p_list,axis=1)
        p = torch.cat(p_list, dim=1)
        p = torch.reshape(p,(p.shape[0]*p.shape[1],p.shape[2])).contiguous()
        query_points = p[:,0:3].contiguous()
        query_points = query_points.unsqueeze(dim=0)
        
        bvh = bvh_distance_queries.BVH()

        torch.cuda.synchronize()
        torch.cuda.synchronize()
        #计算所有点到障碍物三角网络的最近距离
        distance, closest_points, closest_faces, closest_bcs= bvh(triangles_obs, query_points)
        torch.cuda.synchronize()
        #unsigned_distance = abs()
        #print(distance.shape)
        distance = torch.sqrt(distance).squeeze()
        distance = torch.reshape(distance, (-1, pointsize))
        whole_distance,_ = torch.min(distance, dim=1)
        #distance = distance.detach().cpu().numpy()


        #print(whole_distance)
        whole_dis.append(whole_distance)
        del p, p_list, tg_batch, distance, query_points, bvh,whole_distance
    #unsigned_distance = np.concatenate(whole_p, axis=0)
    unsigned_distance = torch.cat(whole_dis, dim=0)
    #print(unsigned_distance)
    return unsigned_distance#每个采样姿态的最小距离
#采样并筛选有效边界点
def arm_append_list(X_list, Y_list, chain, out_path_, 
                    triangles_obs,
                    numsamples, dim, offset, margin):
    
    OutsideSize = numsamples + 2
    WholeSize = 0

    scale = math.pi/0.5

    while OutsideSize > 0:
        #均匀采样[-0.5 0.5]内点
        P  = torch.rand((5*numsamples,dim),dtype=torch.float32, device='cuda')-0.5
        dP = torch.rand((5*numsamples,dim),dtype=torch.float32, device='cuda')-0.5
        rL = (torch.rand((5*numsamples,1),dtype=torch.float32, device='cuda'))*np.sqrt(3)
        nP = P + torch.nn.functional.normalize(dP,dim=1)*rL
        #nP = torch.rand((8*numsamples,dim),dtype=torch.float32, device='cuda')-0.5
        #随机采样法线方向上的邻域点
        PointsInside = torch.all((nP <= 0.5),dim=1) & torch.all((nP >= -0.5),dim=1)
        #所有点都在-0.5 0.5^3内

        x0 = P[PointsInside,:]
        x1 = nP[PointsInside,:]

        #print(x0.shape[0])
        if(x0.shape[0]<=1):
            continue
        
        th_batch = scale*x0
        print(th_batch.shape)
        where = arm_obstacle_obb(th_batch, chain, out_path_, margin)#.cuda()
        x0 = x0[where]
        x1 = x1[where]
        #print(x0)

        th_batch = scale*x0
        print(th_batch.shape)
        obs_distance0 = arm_obstacle_distance(th_batch, chain, out_path_, triangles_obs)
        print(torch.min(obs_distance0))
        print(torch.max(obs_distance0))
        where_d          =  (obs_distance0 >= offset) & (obs_distance0 <= margin)
        x0 = x0[where_d]
        x1 = x1[where_d]
        y0 = obs_distance0[where_d]

        th_batch = scale*x1
        obs_distance1 = arm_obstacle_distance(th_batch, chain, out_path_, triangles_obs)

        y1 = obs_distance1
        
        print(x0.shape)
        #print(x1.shape)
        #print(y0.shape)
        #print(y1.shape)

        x = torch.cat((x0,x1),1)
        y = torch.cat((y0.unsqueeze(1),y1.unsqueeze(1)),1)

        X_list.append(x)
        Y_list.append(y)
        
        OutsideSize = OutsideSize - x.shape[0]
        WholeSize = WholeSize + x.shape[0]
        
        if(WholeSize > numsamples):
            break
    return X_list, Y_list
#机械臂场景主入口
def arm_rand_sample_bound_points(numsamples, dim, 
                                 v_obs, f_obs, offset, margin,
                                 out_path_ , path_name_, end_effect_):
    numsamples = int(numsamples)

    d = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    #构建机械臂运动链
    chain = pk.build_serial_chain_from_urdf(
        open(out_path_+'/'+path_name_+".urdf").read(), end_effect_)
    chain = chain.to(dtype=dtype, device=d)

    scale = math.pi/0.5
    #构造障碍物三角网格
    v_obs = torch.tensor(v_obs, dtype=torch.float32, device='cuda')
    f_obs = torch.tensor(f_obs, dtype=torch.long, device='cuda')
    t_obs = v_obs[f_obs].unsqueeze(dim=0)

    X_list = []
    Y_list = []

    X_list, Y_list = arm_append_list(X_list, Y_list, chain, out_path_, 
                                    t_obs, numsamples, dim, offset, margin)
  
    X = torch.cat(X_list,0)[:numsamples]
    Y = torch.cat(Y_list,0)[:numsamples]    
    
    sampled_points = X.detach().cpu().numpy()
    distance = Y.detach().cpu().numpy()
    
    distance0 = distance[:,0]
    distance1 = distance[:,1]
    speed  = np.zeros((distance.shape[0],2))
    #speed[:,0] = np.clip(distance0 , a_min = offset, a_max = margin)/margin
    #speed[:,1] = np.clip(distance1 , a_min = offset, a_max = margin)/margin
    # ============================================================
    # [新增] 基于动力学输入饱和 (Input Saturation) 的 CBF 逻辑
    # 公式: v = v_max * sqrt( h / H_max )
    # ============================================================
    
    # 1. 定义物理最大速度 (归一化后通常为 1.0)
    v_max_phys = 1.0 

    # 2. 定义有效制动距离范围 H_max
    #    物理含义：这是从满速减速到0所需的“规划缓冲距离”
    H_max = margin - offset
    if H_max < 1e-6: H_max = 1e-6 # 防止除零

    # 3. 计算当前的有效安全距离 h(x)
    #    h(x) = distance - offset (必须非负)
    h0 = np.maximum(0, distance0 - offset)
    h1 = np.maximum(0, distance1 - offset)

    # 4. 计算考虑动力学的速度限制 (Dynamics-Aware Limit)
    #    这里使用 sqrt 是为了模拟恒定减速度 (Constant Deceleration)
    #    即 v^2 = 2 * a * s 也就是 v = sqrt(2as)
    #    系数 (v_max_phys / sqrt(H_max)) 包含了隐含的加速度 a_max
    
    # 注意：这里加上 1e-8 是为了防止对0开方可能出现的数值微小扰动(虽不常见但保险)
    s0_dynamic = v_max_phys * np.sqrt(h0 / H_max + 1e-12)
    s1_dynamic = v_max_phys * np.sqrt(h1 / H_max + 1e-12)

    # 5. 最终截断 (Clamping)
    #    既不能超过物理最大速度，也不能低于0
    speed[:, 0] = np.clip(s0_dynamic, a_min=0.0, a_max=v_max_phys)
    speed[:, 1] = np.clip(s1_dynamic, a_min=0.0, a_max=v_max_phys)

    # [可选] 打印调试信息，确认有多少点被 CBF 限制了
    # print(f"Sampled {len(speed)} points. Max speed: {np.max(speed)}")

    # ============================================================


    return sampled_points, speed
# ==================================================================================
# 核心修改区域：点/刚体采样 (针对 Gibson, C3D)
# ==================================================================================

def point_obstacle_distance(query_points, triangles_obs):
    """
    计算查询点到障碍物网格的最近距离 (使用 BVH 加速)
    """
    query_points = query_points.unsqueeze(dim=0)
    bvh = bvh_distance_queries.BVH()
    torch.cuda.synchronize()
    
    # 计算距离
    distances, closest_points, closest_faces, closest_bcs = bvh(triangles_obs, query_points)
    
    torch.cuda.synchronize()
    # bvh 返回的是距离的平方，需要开根号
    unsigned_distance = torch.sqrt(distances).squeeze()
    return unsigned_distance

def point_append_list(X_list, Y_list, 
                      triangles_obs, numsamples, dim, offset, margin):
    """
    在边界层采样点，用于训练神经网络学习障碍物附近的精确场
    """
    OutsideSize = numsamples + 2
    WholeSize = 0

    # 循环采样直到满足数量要求
    while OutsideSize > 0:
        # 1. 在 [-0.5, 0.5] 空间内均匀采样点 P
        P  = torch.rand((8*numsamples, dim), dtype=torch.float32, device='cuda') - 0.5
        
        # 2. 生成随机扰动方向 dP
        dP = torch.rand((8*numsamples, dim), dtype=torch.float32, device='cuda') - 0.5
        
        # 3. 随机扰动长度 rL (与维度相关)
        rL = (torch.rand((8*numsamples, 1), dtype=torch.float32, device='cuda')) * np.sqrt(dim)
        
        # 4. 生成偏移点 nP (P 沿 dP 方向移动 rL)
        nP = P + torch.nn.functional.normalize(dP, dim=1) * rL
        
        # 5. 确保点仍在边界框内
        PointsInside = torch.all((nP <= 0.5), dim=1) & torch.all((nP >= -0.5), dim=1)
        
        x0 = P[PointsInside, :]
        x1 = nP[PointsInside, :]

        if(x0.shape[0] <= 1):
            continue

        # 6. 计算 x0 到障碍物的距离
        obs_distance0 = point_obstacle_distance(x0, triangles_obs)
        
        # 7. 筛选：只保留位于“关注区域”内的点
        # 原逻辑：保留 (offset, margin) 之间的点
        # CBF 逻辑：这部分主要是为了采样分布，可以保持不变，重点在后面如何计算 speed
        where_d = (obs_distance0 > offset) & (obs_distance0 < margin)
        
        x0 = x0[where_d]
        x1 = x1[where_d]
        y0 = obs_distance0[where_d]

        # 计算 x1 的距离
        obs_distance1 = point_obstacle_distance(x1, triangles_obs)
        y1 = obs_distance1

        # 拼接数据
        x = torch.cat((x0, x1), 1)
        y = torch.cat((y0.unsqueeze(1), y1.unsqueeze(1)), 1)

        X_list.append(x)
        Y_list.append(y)
        
        OutsideSize = OutsideSize - x.shape[0]
        WholeSize = WholeSize + x.shape[0]
        
        if(WholeSize > numsamples):
            break
            
    return X_list, Y_list


def point_rand_sample_bound_points(numsamples, dim, 
                                    v_obs, f_obs, offset, margin):
    """
    针对 Gibson/C3D 的核心采样与 Ground Truth 生成函数
    在此处引入 CBF 约束修改
    """
    numsamples = int(numsamples)

    # 准备障碍物网格数据
    v_obs = torch.tensor(v_obs, dtype=torch.float32, device='cuda')
    f_obs = torch.tensor(f_obs, dtype=torch.long, device='cuda')
    t_obs = v_obs[f_obs].unsqueeze(dim=0)
    
    X_list = []
    Y_list = []
    
    # 执行采样
    X_list, Y_list = point_append_list(X_list, Y_list, t_obs, numsamples, dim, offset, margin)
   
    X = torch.cat(X_list, 0)[:numsamples]
    Y = torch.cat(Y_list, 0)[:numsamples]

    sampled_points = X.detach().cpu().numpy()
    distance = Y.detach().cpu().numpy()
    
    distance0 = distance[:, 0]
    distance1 = distance[:, 1]
    speed  = np.zeros((distance.shape[0], 2))

    # ============================================================
    # [修改重点] 引入控制障碍函数 (CBF) 逻辑定义 Ground Truth 速度
    # ============================================================
    # 原始逻辑 (Linear Clipping):
    # speed = np.clip(distance, offset, margin) / margin
    # 问题：当 distance < offset (撞墙) 时，速度仍为 offset/margin (非零)，这不安全。

    # 新逻辑 (CBF-induced Safety Profile):
    # 1. 定义安全函数 h(x) = distance - d_safe
    #    这里 offset 就是 d_safe (绝对安全距离)
    d_safe = offset
    
    # 2. 计算 h(x)
    h0 = distance0 - d_safe
    h1 = distance1 - d_safe
    
    # 3. 计算 CBF 增益 gamma
    #    我们希望在 distance = margin 时，机器人能达到全速 (1.0)。
    #    根据 CBF: S <= gamma * h
    #    1.0 = gamma * (margin - offset)  =>  gamma = 1.0 / (margin - offset)
    #    注意：分母防止为0 (margin 通常大于 offset)
    effective_dist = margin - offset
    if effective_dist < 1e-6:
        effective_dist = 1e-6
    gamma = 1.0 / effective_dist

    # 4. 应用 ReLU 形式的 CBF 约束
    #    S_cbf = gamma * ReLU(h(x))
    #    如果 h(x) < 0 (进入不安全区)，ReLU 使其为 0，速度强制归零。
    s0_cbf = gamma * np.maximum(0, h0)
    s1_cbf = gamma * np.maximum(0, h1)

    # 5. 最终速度取 min(1.0, S_cbf)
    #    不能超过物理最大速度 1.0
    speed[:, 0] = np.clip(s0_cbf, a_min=0.0, a_max=1.0)
    speed[:, 1] = np.clip(s1_cbf, a_min=0.0, a_max=1.0)

    # 打印统计信息以便调试 (可选)
    # print(f"[CBF Info] Gamma: {gamma:.2f}, Offset: {offset}, Margin: {margin}")
    # print(f"[Speed Stat] Zero Speed Count: {np.sum(speed == 0)}")
    
    return sampled_points, speed

# ==================================================================================
# 主入口函数
# ==================================================================================

def sample_speed(path, numsamples, dim):
    try:
        global out_path
        out_path = os.path.dirname(path)
        global path_name 
        path_name = os.path.splitext(os.path.basename(out_path))[0]
        print('Processing:', path)
        global task_name 
        task_name = out_path.split('/')[2]
        
        # Arm 任务的相关处理 (为了代码兼容性保留)
        if task_name == 'arm':
            global end_effect
            with open(out_path+'/dim') as f:
                iter = 0
                for line in f:
                    data = line.split()
                    if iter==0:
                        dim = int(data[0])
                    else:
                        end_effect = data[0]
                    iter=iter+1
                    
        file_name = os.path.splitext(os.path.basename(path))[0]
        input_file = os.path.join(out_path, file_name + '_scaled.off')
        out_file = out_path + '/sampled_points.npy'

        print('Input mesh:', input_file)
        if os.path.exists(out_file):
            print(f'File exists, overwriting: {out_file}')
            # 注意：如果你不想覆盖，可以在这里 return，但为了应用新算法建议覆盖

        limit = 0.5
        # 设定边界范围
        # xmin=[-limit]*dim
        # xmax=[limit]*dim
        
        # 设定 CBF 相关参数 (Margin 和 Offset)
        # 这些参数决定了“势场”的范围和安全缓冲区的厚度
        if task_name == 'c3d' or task_name == 'test':
            margin = limit / 5.0   # 0.1
            offset = margin / 10.0 # 0.01 (安全距离)
        elif task_name == 'gibson':
            margin = limit / 12.0  # ~0.04
            offset = margin / 10.0 # ~0.004
        else:
            # 默认 fallback
            margin = limit / 12.0
            offset = margin / 10.0 

        # 读取网格
        v, f = igl.read_triangle_mesh(input_file)

        start = timer()
        
        # 根据任务类型调用不同的采样函数
        if task_name == 'arm':
            # 机械臂任务 (代码未修改 CBF，保持原样或自行类推)
            # 需要从 arm_rand_sample_bound_points 导入
            # 为了简化，这里假设你使用原始文件中的 arm 函数
            from dataprocessing.speed_sampling_gpu import arm_rand_sample_bound_points
            sampled_points, speed = arm_rand_sample_bound_points(
                numsamples, dim, v, f, offset, margin, out_path, path_name, end_effect)
        else:
            # 点/刚体任务 (C3D, Gibson) - 使用我们修改后的 CBF 版本
            sampled_points, speed = point_rand_sample_bound_points(
                numsamples, dim, v, f, offset, margin)

        end = timer()
        print(f"Sampling time: {end-start:.4f}s")

        # 生成环境 latent code B (保持不变)
        B = 0.5 * np.random.normal(0, 1, size=(3, 128))

        # 保存结果
        np.save('{}/sampled_points'.format(out_path), sampled_points)
        np.save('{}/speed'.format(out_path), speed)
        np.save('{}/B'.format(out_path), B)
        
    except Exception as err:
        print('Error with {}: {}'.format(path, traceback.format_exc()))
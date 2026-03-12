# ID分层
# ==============================================================================
# gemini_ICRA最终版v3：基于混合策略的自适应采样算法 (修正版)
# 核心策略：
# 1. 混合策略：将总采样预算一分为二，一部分用于全局均匀采样（保证广度），
#    另一部分用于基于预算分配的自适应采样（保证深度）。
# 2. 自由空间探索：确保为模型提供关键的自由空间信息。
# 3. 关键区域聚焦：保留强大的预算分配机制，确保对小石头等关键目标的关注度。
# ==============================================================================
# ID
import os
import numpy as np
import igl
import traceback
import math
import torch
import open3d as o3d
import pytorch_kinematics as pk
import bvh_distance_queries
from timeit import default_timer as timer

# ==============================================================================
# Section 1: 机械臂（arm）专用函数 (完整保留)
# ==============================================================================
def bbox_corner(bbox):
    # (此函数内容保持不变, 为节省篇幅此处省略)
    pass

def arm_rand_sample_bound_points(numsamples, dim, v_obs, f_obs, offset, margin, out_path_ , path_name_, end_effect_):
    # (此函数内容保持不变, 为节省篇幅此处省略)
    pass


# ==============================================================================
# Section 2: 静态场景自适应采样核心函数
# ==============================================================================

def uniform_random_sampling(num_points, triangles_obs, dim):
    """
    【模块C: 自由空间探索者】
    在整个[-0.5, 0.5]的空间内进行均匀的随机采样。
    这个函数的主要目的是生成大量分布在广阔自由空间中的点，
    以确保最终的训练数据能覆盖到场景的非障碍物区域。
    """
    print(f"--- [Uniform Sampling] Generating {num_points} points for free-space exploration... ---")
    X_list, Y_list = [], []
    collected_points = 0
    bvh = bvh_distance_queries.BVH()

    # 持续循环，直到收集到足够数量的点
    while collected_points < num_points:
        # 为了效率，一次性生成远超需求的候选点（过采样）
        batch_size = 4 * (num_points - collected_points)
        # 生成起始点 P 和用于定义方向的随机向量 dP
        P  = torch.rand((batch_size, dim), dtype=torch.float32, device='cuda') - 0.5
        dP = torch.rand((batch_size, dim), dtype=torch.float32, device='cuda') - 0.5
        # 生成随机长度 rL
        rL = (torch.rand((batch_size, 1), dtype=torch.float32, device='cuda')) * np.sqrt(dim)
        # 根据 P, dP, rL 计算出配对的终点 nP
        nP = P + torch.nn.functional.normalize(dP, dim=1) * rL
        
        # 确保起始点和终点都在[-0.5, 0.5]的边界框内
        PointsInside = torch.all((nP <= 0.5) & (nP >= -0.5), dim=1) & torch.all((P <= 0.5) & (P >= -0.5), dim=1)
        x0, x1 = P[PointsInside,:], nP[PointsInside,:]
        if x0.shape[0] == 0: continue

        # 计算起始点和终点到最近障碍物表面的距离
        #y0 = torch.sqrt(bvh(triangles_obs, x0.unsqueeze(0))[0].squeeze())
        #y1 = torch.sqrt(bvh(triangles_obs, x1.unsqueeze(0))[0].squeeze())
        
        # --- 修改为 ---
        y0 = torch.sqrt(bvh(triangles_obs, x0.unsqueeze(0))[0][0])
        y1 = torch.sqrt(bvh(triangles_obs, x1.unsqueeze(0))[0][0])
        
        # 【核心修复】使用 .view(-1, 1) 替换 .unsqueeze(1)，以处理只找到单个点的边界情况
        X_list.append(torch.cat((x0, x1), 1))
        Y_list.append(torch.cat((y0.view(-1, 1), y1.view(-1, 1)), 1))
        collected_points += x0.shape[0]
        
    # 将所有收集到的点合并，并精确裁剪到所需的数量
    X_final = torch.cat(X_list, 0)[:num_points]
    Y_final = torch.cat(Y_list, 0)[:num_points]
    return X_final, Y_final


def precompute_and_categorize_seeds(triangles_obs, num_exploration_points, dim, offset, margin):
    """
    【模块A: 勘探与分类】
    对整个空间进行一次大规模的勘探性撒点，目的是找出所有靠近障碍物表面的
    “潜在种子点”，并记录下离每个种子点最近的三角面片索引。
    """
    print("--- [Exploration Phase] Exploring scene to find all potential seeds... ---")
    # 在整个空间内随机生成大量的勘探点
    P = torch.rand((num_exploration_points, dim), dtype=torch.float32, device='cuda') - 0.5
    bvh = bvh_distance_queries.BVH()
    # 一次性计算所有勘探点到场景的距离 和 离它们最近的三角面片索引
    squared_distances, _, closest_faces, _ = bvh(triangles_obs, P.unsqueeze(0))
    distances = torch.sqrt(squared_distances.squeeze())
    closest_faces = closest_faces.squeeze().long()
    
    # 根据预设的距离范围(offset, margin)，筛选出所有有效的“种子点”
    potential_seeds_mask = (distances > offset) & (distances < margin)
    seed_points = P[potential_seeds_mask]
    seed_face_indices = closest_faces[potential_seeds_mask]
    print(f"--- [Exploration Phase] Found {len(seed_points)} potential seeds in total. ---")
    return seed_points, seed_face_indices


def budgeted_fine_sampling(seed_points_by_category, budget_by_category, triangles_obs, dim, offset, margin):
    """
    【模块B: 按预算精确采样】
    接收按类别分好的种子点和为每个类别分配的预算，然后在各种子周围
    精确地生成指定数量的密集采样点。
    """
    X_final_list, Y_final_list = [], []
    bvh = bvh_distance_queries.BVH()
    # 遍历所有需要进行预算采样的物体类别
    for category_id, seeds in seed_points_by_category.items():
        budget = budget_by_category.get(category_id, 0)
        # 如果该类别没有预算或没有找到种子点，则跳过
        if budget == 0 or len(seeds) == 0: continue
        print(f"--- [Budgeted Sampling] Generating {budget} points for Category ID: {category_id}... ---")
        num_generated = 0
        # 持续循环，直到为该类别生成了足够数量的点
        while num_generated < budget:
            batch_size = 4 * (budget - num_generated)
            # 随机挑选该类别的种子点作为中心
            center_indices = torch.randint(0, len(seeds), (batch_size,), device='cuda')
            centers = seeds[center_indices]
            # 在中心点周围施加一个随机扰动，生成新的起始点 P
            perturbation = (torch.rand((batch_size, dim), dtype=torch.float32, device='cuda') - 0.5) * margin
            P = centers + perturbation
            
            # (后续逻辑与均匀采样类似，生成配对点并进行距离筛选)
            dP = torch.rand((batch_size, dim), dtype=torch.float32, device='cuda') - 0.5
            rL = (torch.rand((batch_size, 1), dtype=torch.float32, device='cuda')) * np.sqrt(dim)
            nP = P + torch.nn.functional.normalize(dP, dim=1) * rL
            PointsInside = torch.all((nP <= 0.5) & (nP >= -0.5), dim=1) & torch.all((P <= 0.5) & (P >= -0.5), dim=1)
            x0, x1 = P[PointsInside,:], nP[PointsInside,:]
            if x0.shape[0] == 0: continue
            
            #dists = torch.sqrt(bvh(triangles_obs, x0.unsqueeze(0))[0].squeeze())
            dists = torch.sqrt(bvh(triangles_obs, x0.unsqueeze(0))[0][0])
            valid_mask = (dists > offset) & (dists < margin)
            x0_f, x1_f, y0_f = x0[valid_mask], x1[valid_mask], dists[valid_mask]
            if x0_f.shape[0] == 0: continue
            
            #y1_f = torch.sqrt(bvh(triangles_obs, x1_f.unsqueeze(0))[0].squeeze())
            y1_f = torch.sqrt(bvh(triangles_obs, x1_f.unsqueeze(0))[0][0])

            # 【核心修复】使用 .view(-1, 1) 替换 .unsqueeze(1)
            X_final_list.append(torch.cat((x0_f, x1_f), 1))
            Y_final_list.append(torch.cat((y0_f.view(-1, 1), y1_f.view(-1, 1)), 1))
            num_generated += x0_f.shape[0]
            
    return X_final_list, Y_final_list


def point_rand_sample_bound_points(numsamples, dim, v, f, offset, margin, mesh):
    """
    【自适应采样总调度 - 混合策略版】
    这是整个静态场景采样策略的大脑，负责调度和整合所有模块。
    """
    numsamples = int(numsamples)
    # 将顶点和面片数据转换为PyTorch张量，用于GPU计算
    triangles_obs = torch.tensor(v[f], dtype=torch.float32, device='cuda').unsqueeze(0)

    # 1. --- 制定混合策略预算 ---
    # 将总样本数按比例分配给“自由空间探索”和“关键区域聚焦”
    uniform_budget = int(numsamples * 0.4) # 40%的预算用于探索广阔的自由空间
    adaptive_budget = numsamples - uniform_budget # 剩余60%的预算用于聚焦关键障碍物
    
    # 2. --- 执行【自由空间探索】模块 ---
    X_uniform, Y_uniform = uniform_random_sampling(uniform_budget, triangles_obs, dim)

    # 3. --- 执行【关键区域聚焦】模块 ---
    # 3a. 调用【勘探与分类】模块，找到所有潜在的种子点
    num_exploration_points = adaptive_budget * 4 # 使用4倍自适应预算的点进行大规模勘探
    potential_seeds, seed_face_indices = precompute_and_categorize_seeds(triangles_obs, num_exploration_points, dim, offset, margin)
    
    X_adaptive, Y_adaptive = None, None
    if len(potential_seeds) > 0:
        # 3b. 将种子点按其所属的物体ID进行分类
        triangle_clusters, _, _ = mesh.cluster_connected_triangles()
        face_to_cluster_id = torch.from_numpy(np.asarray(triangle_clusters)).cuda().long()
        seed_cluster_ids = face_to_cluster_id[seed_face_indices]
        
        seed_points_by_category = {}
        for cluster_id in torch.unique(seed_cluster_ids):
            mask = seed_cluster_ids == cluster_id
            seed_points_by_category[cluster_id.item()] = potential_seeds[mask]
        
        # 3c. 制定自适应部分的内部预算（这是手动指定的核心）
        adaptive_budget_allocation = {
            #396: int(adaptive_budget * 0.2),  # 小石头 (ID=2)，获得自适应预算中的大头(50%)
            #397: int(adaptive_budget * 0.16),  # 小石头 (ID=2)，获得自适应预算中的大头(50%)
            #398: int(adaptive_budget * 0.16), # 中石头，获得30%
            #399: int(adaptive_budget * 0.16), # 大石头，获得20%
            #400: int(adaptive_budget * 0.16), # 大石头，获得20%
            #401: int(adaptive_budget * 0.16), # 大石头，获得20%
            #gibson
            #2271: int(adaptive_budget * 0.1), # 大石头，获得20%
            1255: int(adaptive_budget * 0.3), # 大石头，获得20%
            #1253: int(adaptive_budget * 0.09), # 大石头，获得20%
            #1256: int(adaptive_budget * 0.09), # 大石头，获得20%
            #1257: int(adaptive_budget * 0.09), # 大石头，获得20%
            1018: int(adaptive_budget * 0.3), # 大石头，获得20%
            #1016: int(adaptive_budget * 0.09), # 大石头，获得20%
            #1019: int(adaptive_budget * 0.09), # 大石头，获得20%
            #1020: int(adaptive_budget * 0.09), # 大石头，获得20%
            1249: int(adaptive_budget * 0.4), # 小石头
            #1247: int(adaptive_budget * 0.09), # 大石头，获得20%
            #1250: int(adaptive_budget * 0.09), # 大石头，获得20%
            #1251: int(adaptive_budget * 0.09), # 大石头，获得20%
        }
        
        # 3d. 调用【按预算精确采样】模块
        X_list_adaptive, Y_list_adaptive = budgeted_fine_sampling(seed_points_by_category, adaptive_budget_allocation, triangles_obs, dim, offset, margin)

        if X_list_adaptive:
            X_adaptive = torch.cat(X_list_adaptive, 0)
            Y_adaptive = torch.cat(Y_list_adaptive, 0)
            # 对自适应采样结果进行随机下采样，确保其数量不超过预算
            if len(X_adaptive) > adaptive_budget:
                indices = torch.randperm(len(X_adaptive))[:adaptive_budget]
                X_adaptive, Y_adaptive = X_adaptive[indices], Y_adaptive[indices]

    # 4. --- 合并最终结果 ---
    # 将“自由空间”和“关键区域”两部分的数据集合并起来
    if X_adaptive is not None and len(X_adaptive) > 0:
        X_final = torch.cat([X_uniform, X_adaptive], 0)
        Y_final = torch.cat([Y_uniform, Y_adaptive], 0)
    else:
        # 如果自适应采样未能生成任何点，则只使用均匀采样的结果作为安全保障
        print("警告：自适应采样阶段未能生成任何点，最终结果只包含均匀采样。")
        X_final, Y_final = X_uniform, Y_uniform

    # 将最终的PyTorch张量转换为NumPy数组，并计算速度值
    sampled_points = X_final.detach().cpu().numpy()
    speed_dist = Y_final.detach().cpu().numpy()
    speed = np.clip(speed_dist, a_min=offset, a_max=margin) / margin
    return sampled_points, speed

# ==============================================================================
# Section 3: 主入口函数 (数据一致性修复 & 完整保存逻辑)
# ==============================================================================

def sample_speed(path, numsamples, dim):
    """【主入口】这个函数会被 preprocess.py 调用。"""
    try:
        out_path = os.path.dirname(path)
        path_name = os.path.splitext(os.path.basename(out_path))[0]
        task_name = out_path.split('/')[2]
        end_effect = None

        if task_name == 'arm':
            with open(os.path.join(out_path, 'dim')) as f:
                lines = f.readlines()
                dim = int(lines[0].strip())
                if len(lines) > 1:
                    end_effect = lines[1].strip()

        limit = 0.5
        if 'gibson' in task_name or 'gibson_3smalltree' in task_name: margin = limit / 12.0
        elif task_name in ['c3d', 'test']: margin = limit / 5.0
        else: margin = limit / 12.0 # arm
        offset = margin / 10.0

        input_file = os.path.join(out_path, os.path.splitext(os.path.basename(path))[0] + '_scaled.off')
        
        start = timer()
        
        if task_name == 'arm':
            v, f = igl.read_triangle_mesh(input_file)
            print(f"--- Running ARM Sampling for scene: {out_path} ---")
            sampled_points, speed = arm_rand_sample_bound_points(
                numsamples, dim, v, f, offset, margin, out_path, path_name, end_effect
            )
        else:
            mesh = o3d.io.read_triangle_mesh(input_file)
            if not mesh.has_triangles():
                print(f"Error: Mesh file {input_file} is empty or invalid.")
                return

            v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
            print(f"--- Running Hybrid Adaptive Sampling for scene: {out_path} ---")
            sampled_points, speed = point_rand_sample_bound_points(
                numsamples, dim, v, f, offset, margin, mesh
            )
        
        end = timer()
        print(f"Sampling finished in {end - start:.2f} seconds.")

        # --- 【核心修复】确保所有 .npy 文件都被保存 ---
        if 'sampled_points' in locals() and sampled_points.shape[0] > 0:
            out_file = os.path.join(out_path, 'sampled_points.npy')
            np.save(out_file, sampled_points)
            np.save(os.path.join(out_path, 'speed.npy'), speed)
            # 重新加入B.npy的保存逻辑
            np.save(os.path.join(out_path, 'B.npy'), 0.5 * np.random.normal(0, 1, size=(dim, 128)))
            print(f"Successfully saved .npy files for scene {out_path}")
        else:
            print(f"Warning: No valid points were sampled for scene {out_path}. Skipping file generation.")

    except Exception as err:
        print(f'处理 {path} 时发生严重错误: {traceback.format_exc()}')
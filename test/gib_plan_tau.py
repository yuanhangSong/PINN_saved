import sys
sys.path.append('.')
from models import model_res_sigmoid_multi as md
import torch
import numpy as np
import os
from torch.autograd import Variable
from timeit import default_timer as timer

# ================= 实验核心函数 =================
def run_planning_experiment(model, start_conf, B_latent, exp_mode="normal"):
    print(f"\n>>> Starting Experiment: MODE = [{exp_mode}]")
    XP = start_conf.clone()
    
    # 记录轨迹
    point0 = []
    point0.append(XP[:, 0:3].clone())
    
    # 计算初始距离
    dis = torch.norm(XP[:, 3:6] - XP[:, 0:3])
    iter_count = 0
    
    # 设置调试标志
    f_zero = (exp_mode == "zero_tau")
    f_const = (exp_mode == "const_tau")

    # [调整1] 放宽阈值到 0.08 (避免在 0.06 附近死循环)
    while dis > 0.08:
        # 断开计算图
        XP = XP.detach()
        XP.requires_grad_(True)
        
        # 计算梯度
        if exp_mode == "normal":
            final_grad = model.Gradient(XP.clone(), B_latent)
        else:
            # 调试模式手动求导
            T_val = model.TravelTimes(XP, B=B_latent, force_zero=f_zero, force_const=f_const)
            grad_outputs = torch.ones_like(T_val)
            g = torch.autograd.grad(
                outputs=T_val, inputs=XP, grad_outputs=grad_outputs,
                create_graph=False, retain_graph=False
            )[0]
            
            grad_start = g[:, 0:3]
            grad_norm = torch.norm(grad_start)
            
            # 调试模式下打印一次初始梯度模长
            if iter_count == 0:
                print(f"    [DEBUG] Iter 0 Raw Gradient Norm: {grad_norm.item():.4f}")

            if grad_norm > 1e-8:
                direction = -(grad_start / grad_norm)
                final_grad = torch.cat((direction, torch.zeros_like(direction)), dim=1)
            else:
                final_grad = torch.zeros_like(XP)

        XP.requires_grad_(False)

        # [调整2] 自适应步长 (Adaptive Step Size)
        # 正常步长 0.03
        current_step = 0.03
        
        # 如果距离小于 0.2，步长减小到 0.005 (精细操作)
        if dis < 0.2:
            current_step = 0.005
        
        # 如果距离小于 0.1，步长减小到 0.002 (微调)
        if dis < 0.1:
            current_step = 0.002
            
        # Zero Tau 模式很容易飞出去，强制小步长
        if exp_mode == "zero_tau":
            current_step = 0.005

        XP = XP + current_step * final_grad
        
        dis = torch.norm(XP[:, 3:6] - XP[:, 0:3])
        point0.append(XP[:, 0:3].clone())
        
        iter_count += 1
        
        # 打印频率调整
        if iter_count % 20 == 0:
            print(f"    Iter: {iter_count:03d} | Dist: {dis.item():.4f} | Step: {current_step}")
            
        # [调整3] 增加最大迭代次数
        if iter_count > 1000:
            print(f"    [TIMEOUT] Stopped at Dist: {dis.item():.4f}")
            break
            
    # 循环结束
    print(f"    Done. Final Dist: {dis.item():.4f}")
    return point0

# ================= 主程序 =================
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Running on device: {device}")

    # 1. 加载模型
    modelPath = './Experiments/Gib_multi'
    dataPath = './datasets/gibson/'
    womodel = md.Model(modelPath, dataPath, 3, 2, device=device)
    try:
        womodel.load('./Experiments/Gib_multi/Model_Epoch_10000_ValLoss_1.221157e-01.pt')
    except Exception as e:
        print(f"Error loading model: {e}")
        exit()
        
    womodel.network.eval()

    # 2. 准备数据
    gib_id = 0
    print(f"Loading Environment {gib_id}...")
    try:
        B = np.load("datasets/gibson/"+str(gib_id)+"/B.npy")
        B = Variable(torch.Tensor(B)).to(device)
    except:
        print("Error: B.npy not found. Make sure datasets are correct.")
        exit()

    # 设置起点和终点
    start_goal = np.array([[-6,-7,-6, 2,7,-2.5]])
    XP_input = Variable(torch.Tensor(start_goal)).to(device)
    XP_input = XP_input / 20.0 
    target_point = XP_input[:, 3:6].clone()

    # 3. 运行三组实验并保存
    experiments = ["normal", "const_tau", "zero_tau"]
    
    for mode in experiments:
        # 运行规划
        path_points = run_planning_experiment(womodel, XP_input, B, exp_mode=mode)
        
        # 拼接完整路径
        full_path = path_points + [target_point]
        xyz = torch.cat(full_path).to('cpu').data.numpy()
        
        # 保存文件
        file_name = f"path_{mode}.npy"
        np.save(file_name, xyz)
        print(f"[Success] Saved {file_name}")

    print("\nAll experiments finished.")
    print("Please download: path_normal.npy, path_const.npy, path_zero.npy")
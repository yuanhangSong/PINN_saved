import sys
sys.path.append('.')
from models import model_res_sigmoid_multi_cbf_35 as md
from os import path
import os  # <--- 1. 确保导入 os

# 你修改后的路径
#modelPath = './Experiments/Gib_multi_cbf_50w_1224' 

#原方法路径
#modelPath = './Experiments/Gib_multi_50w_1224'
modelPath = './Experiments/Gib_multi_cbf_35'
#modelPath = './Experiments/Gib_multi_cbf_loss_100w_warm_126'

# <--- 2. 加入这行代码：如果文件夹不存在，就自动创建
if not os.path.exists(modelPath):
    os.makedirs(modelPath)



dataPath = './datasets/gibson/'

model    = md.Model(modelPath, dataPath, 3, 2, device='cuda:0')

model.train()


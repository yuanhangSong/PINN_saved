import sys
sys.path.append('.')
from models import model_res_sigmoid_multi_cbf_35 as md
from os import path
import os  # <--- 1. 确保导入 os

modelPath = './Experiments/C3D_multi_cbf_35'

# <--- 2. 加入这行代码：如果文件夹不存在，就自动创建
if not os.path.exists(modelPath):
    os.makedirs(modelPath)

dataPath = './datasets/c3d/'

model    = md.Model(modelPath, dataPath, 3, 8, device='cuda:2')

model.train()


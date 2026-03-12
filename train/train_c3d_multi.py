# model使用原始模型
import sys
import os
sys.path.append('.')
from models import model_res_sigmoid_multi as md
from os import path

#modelPath = './Experiments/C3D_multi'
modelPath = './Experiments/c3d_cbf'
# <--- 2. 加入这行代码：如果文件夹不存在，就自动创建
if not os.path.exists(modelPath):
    os.makedirs(modelPath)

dataPath = './datasets/c3d/'

model    = md.Model(modelPath, dataPath, 3, 8, device='cuda:0')

model.train()



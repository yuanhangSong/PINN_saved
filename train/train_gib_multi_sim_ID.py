#sim
import sys
sys.path.append('.')
from models import model_res_sigmoid_multi_back_new as md
from os import path

modelPath = './Experiments/Gib_multi_sim_ID'

dataPath = './datasets/sim_ID/'

model    = md.Model(modelPath, dataPath, 3, 2, device='cuda:1')
#model    = md.Model(modelPath, dataPath, 3, 2, device='cuda:1')
model.train()



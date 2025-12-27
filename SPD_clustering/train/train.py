import torch
import torch.nn as nn

# from learning_to_learn_time import Learning_to_learn_global_training
from learning_to_learn_implicit_new_new_new_time import Learning_to_learn_global_training
from LSTM_Optimizee_Model import LSTM_Optimizee_Model
from hand_optimizer.handcraft_optimizer import Hand_Optimizee_Model
from DataSet.KYLBERG import KYLBERG
from utils import FastRandomIdentitySampler

import config_time

opt = config_time.parse_opt()
opt.batchsize_para=opt.category_num*opt.sample_num
print(opt)

LSTM_Optimizee = LSTM_Optimizee_Model(opt, opt.DIM, opt.DIM, opt.DIM, batchsize_data=opt.batchsize_data, batchsize_para=opt.batchsize_para).cuda()
# if opt.loadpretrain == True:
# 	checkpoint = torch.load(opt.prepath)
# 	LSTM_Optimizee.load_state_dict(checkpoint,strict=False)
# 	checkpoint2 = torch.load(opt.prepath2)
# 	LSTM_Optimizee.load_state_dict(checkpoint,strict=False)

# checkpoint = torch.load('/home/mcislab/unified/SPD/spd_cluster_new/1000_inner5_observe_15_26_-grad/1450_0.1_hand_optimizer_lr1_Observe26_Epochs1500_Optimizee_Train_Steps100_train_steps5d5_twoLSTM_Optimizee_lr0.001_iteration10000_nomoment_30_3_d5_twoLSTMtwo_updatestate_Optimizeelr_2_5000.pth')
# LSTM_Optimizee.load_state_dict(checkpoint)


Hand_Optimizee = Hand_Optimizee_Model(opt.hand_optimizer_lr).cuda()

print('pretrain finsist')

train_mnist = KYLBERG(opt.datapath, train=True)
'''
train_loader = torch.utils.data.DataLoader(
    train_mnist, batch_size=opt.batchsize_data,
    sampler=FastRandomIdentitySampler(train_mnist, num_instances=opt.num_instances),
    drop_last=True, pin_memory=True, num_workers=opt.nThreads)
'''

train_loader = torch.utils.data.DataLoader(
        train_mnist, batch_size=opt.batchsize_data,shuffle=True, drop_last=False, num_workers=0)


global_loss_list ,flag = Learning_to_learn_global_training(opt,Hand_Optimizee,LSTM_Optimizee,train_loader)
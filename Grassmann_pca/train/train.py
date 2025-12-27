import torch
import torch.nn as nn

# from learning_to_learn_implicit_new_unified_time import Learning_to_learn_global_training
from learning_to_learn_implicit_new_new import Learning_to_learn_global_training
# from learning_to_learn_original import Learning_to_learn_global_training
from LSTM_Optimizee_Model import LSTM_Optimizee_Model
from hand_optimizer.handcraft_optimizer import Hand_Optimizee_Model
from DataSet.MNIST import MNIST
from utils import FastRandomIdentitySampler

import config

opt = config.parse_opt()
print('-----------------------')
print(opt)

LSTM_Optimizee = LSTM_Optimizee_Model(opt,opt.DIM, opt.outputDIM, batchsize_data=opt.batchsize_data, batchsize_para=opt.batchsize_para).cuda()

# if opt.Pretrain==True:
# 	checkpoint2 = torch.load(opt.prepath2)
# 	LSTM_Optimizee.load_state_dict(checkpoint2,strict=False)
# 	checkpoint = torch.load(opt.prepath)
# 	LSTM_Optimizee.load_state_dict(checkpoint,strict=False)

checkpoint = torch.load('/home/mcislab/unified/grassmann/PCA_implicit/observe1500_2000_outer_0.00001/new_new5999_0.01_Decay40000_Observe2000_Epochs1000000_Optimizee_Train_Steps1000_train_steps50_hand_optimizer_lr1e-06.pth')

LSTM_Optimizee.load_state_dict(checkpoint)


#checkpoint2 = torch.load(opt.prepath)
#LSTM_Optimizee.load_state_dict(checkpoint2)

Hand_Optimizee = Hand_Optimizee_Model(opt.hand_optimizer_lr*100).cuda()

print('pretrain finsist')

train_mnist = MNIST(opt.datapath, train=True)
'''
train_loader = torch.utils.data.DataLoader(
    train_mnist, batch_size=opt.batchsize_data,
    sampler=FastRandomIdentitySampler(train_mnist, num_instances=opt.num_instances),
    drop_last=True, pin_memory=True, num_workers=opt.nThreads)
'''

train_loader = torch.utils.data.DataLoader(
        train_mnist, batch_size=opt.batchsize_data,shuffle=True, drop_last=True, num_workers=0)


global_loss_list ,flag = Learning_to_learn_global_training(opt,Hand_Optimizee,LSTM_Optimizee,train_loader)
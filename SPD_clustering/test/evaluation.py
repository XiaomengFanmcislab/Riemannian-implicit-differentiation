import torch
import torch.nn as nn
from torch.autograd import Variable as V
from timeit import default_timer as timer

from learning_to_learn import Learning_to_learn_global_training
from LSTM_Optimizee_Model import LSTM_Optimizee_Model
from DataSet.KYLBERG import KYLBERG

import config_evaluation
# from learner3_save_1000 import Learner
from learner3_save_alone import Learner
# from learner_time import Learner





opt = config_evaluation.parse_opt()
print(opt)
LSTM_Optimizee = LSTM_Optimizee_Model(opt, opt.DIM, opt.DIM, opt.DIM, batchsize_data=opt.batchsize_data, batchsize_para=opt.batchsize_para).cuda()

# checkpoint = torch.load('checkpoint/1000_0.1_hand_optimizer_lr1_Observe26_Epochs1500_Optimizee_Train_Steps100_train_steps5d5_twoLSTM_Optimizee_lr0.001_iteration10000_nomoment_30_3_d5_twoLSTMtwo_updatestate_Optimizeelr_2_5000.pth')
# LSTM_Optimizee.load_state_dict(checkpoint)
checkpoint = torch.load('/home/smbu/fxm/unified/SPD/spd_cluster_new/1450_1000_inner5_observe_15_26_-grad/1400_0.1_hand_optimizer_lr1_Observe26_Epochs1500_Optimizee_Train_Steps100_train_steps5d5_twoLSTM_Optimizee_lr0.001_iteration10000_nomoment_30_3_d5_twoLSTMtwo_updatestate_Optimizeelr_2_5000.pth')
LSTM_Optimizee.load_state_dict(checkpoint)
# checkpoint2 = torch.load('models/d5_twoLSTMtwo_updatestate_Optimizeelr_3_5000.pth')
# LSTM_Optimizee.load_state_dict(checkpoint2,strict=False)
# checkpoint = torch.load('models/d5_twoLSTM_Optimizee_lr0.001_iteration1000_nomoment_30_3.pth')
# LSTM_Optimizee.load_state_dict(checkpoint,strict=False)

train_mnist = KYLBERG(opt.datapath, train=True)
train_loader = torch.utils.data.DataLoader(
        train_mnist, batch_size=opt.batchsize_data,shuffle=True, drop_last=False, num_workers=0)

LSTM_Learner = Learner(opt.DIM, opt.batchsize_para, LSTM_Optimizee, opt.UnRoll_STEPS, retain_graph_flag=True, reset_theta=True,reset_function_from_IID_distirbution = True)
LSTM_Learner(train_loader)   




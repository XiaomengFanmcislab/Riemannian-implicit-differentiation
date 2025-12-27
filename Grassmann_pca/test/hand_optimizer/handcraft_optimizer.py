import torch
import torch.nn as nn
from torch.autograd import Variable as V
from MatrixLSTM.MatrixLSTM import MatrixLSTM
from hand_optimizer.retraction_edition2 import Retraction

class Hand_Optimizee_Model(nn.Module): 
    def __init__(self,lr):
        super(Hand_Optimizee_Model,self).__init__()
        self.lr=lr
        self.retraction=Retraction(self.lr)

    def forward(self,grad,M,state):

        PU=torch.matmul(M.permute(0,2,1),grad)
        PU=(PU+PU.permute(0,2,1))/2
        PPU=torch.matmul(M,PU)
        grad_R=grad-PPU

        M_temp = M.clone()
        M_temp = V(M_temp).cuda()

        
        # M_end = self.retraction(M_temp,grad_R, self.lr)
        M_end = self.retraction(M_temp,grad_R)
        # M_M_gradient = torch.autograd.grad(M_end, M, grad_outputs = torch.ones_like(M_end))[0]
        # M_update_gradient = torch.autograd.grad(M_end, grad_R, )
        # print(M_M_gradient)

        #grad_R=grad
        #M=M-self.lr*grad_R

        return M_end, state


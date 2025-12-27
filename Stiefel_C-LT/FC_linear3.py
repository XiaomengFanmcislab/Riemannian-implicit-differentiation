import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F

from retraction_edition2 import Retraction
from retraction_grad2 import Retraction_grad

retraction=Retraction(1)
retraction_grad = Retraction_grad(1)

class FC_linear(nn.Module):
    def __init__(self, dim, outputdim):
        super(FC_linear, self).__init__()
        self.weight = torch.randn(outputdim, dim).cuda()
        nn.init.orthogonal_(self.weight)
        # self.weight = torch.transpose(self.weight, 0, 1)
        self.weight = Variable(self.weight)
        self.weight.requires_grad = True

    def forward(self, x):
        # print('x', x.shape)
        # return torch.matmul(self.weight, x)
        return F.linear(x, self.weight)

    def inner_update(self, grad, lr_inner):
        # weight_temp = torch.clone(self.weight)
        grad = grad[0]
        PU=torch.matmul(self.weight.permute(1,0),grad)
        PU=(PU+PU.permute(1,0))/2
        PPU=torch.matmul(self.weight,PU)
        grad_R=grad-PPU

        self.weight = retraction(self.weight, grad_R, lr_inner)

        self.weight = Variable(self.weight)
        self.weight.requires_grad = True

        return None

    def inner_update_leak(self, grad, lr_inner):
        # weight_temp = torch.clone(self.weight)
        grad = grad[0]
        PU=torch.matmul(self.weight.permute(1,0),grad)
        PU=(PU+PU.permute(1,0))/2
        PPU=torch.matmul(self.weight,PU)
        grad_R=grad-PPU

        self.weight = retraction(self.weight, grad_R, lr_inner)

        # self.weight = Variable(self.weight)
        # self.weight.requires_grad = True

        return None


    def weight_noleak(self):

        self.weight = self.weight.detach()

        self.weight = Variable(self.weight)
        self.weight.requires_grad = True


        return None

    def orthogonal_projection(self, grad):
        grad = grad[0]
        PU=torch.matmul(self.weight.permute(1,0),grad)
        PU=(PU+PU.permute(1,0))/2
        PPU=torch.matmul(self.weight,PU)
        grad_R=grad-PPU

        return grad_R

    def inner_update_implicit(self, update):
        
        weight_update = retraction_grad(self.weight, update, 1)

        return weight_update





    def params(self):
        return self.weight

    # def inner_update(self, ):


    # def outer_update(self, lr_inner):
    #     # orthogonal projection
    #     PU=torch.matmul(param.permute(1,0), self.weight.grad)
    #     PU=(PU+PU.permute(1,0))/2
    #     PPU=torch.matmul(param,PU)
    #     grad_R=self.weight.grad-PPU

    #     new_param = retraction(param, grad_R, lr_inner)

    #     return new_param

        



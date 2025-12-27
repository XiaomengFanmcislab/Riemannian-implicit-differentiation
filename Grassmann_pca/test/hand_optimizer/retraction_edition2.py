import torch
import torch.nn as nn
from torch.autograd import Variable as V
from torch.autograd import Function
# from models.SVDLayer_full import SVDLayer

# svd=SVDLayer()

class Retraction(nn.Module):
    def __init__(self,lr):
        super(Retraction, self).__init__()

        self.beta=lr


    def forward(self, inputs, grad):

        new_point=torch.zeros(inputs.shape).cuda()
        n=inputs.shape[0]
        P=-self.beta*grad
        PV=inputs+P
        for i in range(n):
            temp=PV[i]
            temp_mul=torch.transpose(temp,0,1).mm(temp)
            temp_mul.retain_grad()
            # temp_mul.requires_grad = True
            e_0,v_0=torch.symeig(temp_mul,eigenvectors=True)
            
            # e_0_number = e_0.shape[0]*e_0.shape[1]
            # e_0_norm = torch.norm(e_0)
            # e_0_norm = e_0_norm**2
            # e_0_norm = e_0_norm/e_0_number

        
            # e_1, v_1=torch.eig(temp_mul, eigenvectors = True)
            # e_1 = e_1[:,0]
            # test1 = v_0.mm(torch.diag(e_0)).mm(torch.transpose(v_0,0,1))
            # test2 = v_1.mm(torch.diag(e_1)).mm(torch.transpose(v_1,0,1))
            # print('test1:{}'.format(test1))
            # print('test2:{}'.format(test2))
            # print('temp_mul:{}'.format(temp_mul))

            # print('e_0:{}'.format(e_0))
            # print('e_1:{}'.format(e_1[:,0]))
            # v_0_gradient = torch.autograd.grad(v_0, temp_mul, grad_outputs = torch.ones_like(v_0))
            # print('v_0_gradient:{}'.format(v_0_gradient))
            # v_1_gradient = torch.autograd.grad(v_1, temp_mul, grad_outputs = torch.ones_like(v_0))
            # print('v_1_gradient:{}'.format(v_1_gradient))

            # e_0 = e_0[:,0]
            e_0=abs(e_0)+ abs(torch.randn_like(e_0))*1e-6
            # e_0_gradient = torch.autograd.grad(e_0, temp_mul, grad_outputs = torch.ones_like(e_0), retain_graph =True)
            # print('e_0_gradient')
            # print(e_0_gradient)


            v_0_number  = v_0.shape[0]*v_0.shape[1]
            v_0_norm = torch.norm(v_0)
            v_0_norm = v_0_norm**2
            v_0_norm = v_0_norm/v_0_number
            # print('v_0_norm:{}'.format(v_0_norm))
            v_0 = v_0  + abs(torch.randn_like(v_0))*v_0_norm*1e-2
            # v_0_gradient = torch.autograd.grad(v_0, temp_mul, grad_outputs = torch.ones_like(v_0))
            # print('v_0_gradient')
            # print(v_0_gradient)
            e_0=e_0.pow(-0.5)
            # print(v_0.shape)
            # print(e_0.shape)
            
            # e_1=abs(e_1)+1e-6
            # e_1 = e_1.pow(-0.5)

            
            temp1 = v_0.mm(torch.diag(e_0)).mm(torch.transpose(v_0,0,1))
            # temp2 = v_1.mm(torch.diag(e_1)).mm(torch.transpose(v_1,0,1))
            # print('temp1:{}'.format(temp1))
            # print('temp2:{}'.format(temp2))
            # temp1_gradient = torch.autograd.grad(temp1, temp_mul, grad_outputs = torch.ones_like(temp1))
            # print(temp1_gradient)
            temp=temp.mm(temp1)
            new_point[i]=temp


        return new_point
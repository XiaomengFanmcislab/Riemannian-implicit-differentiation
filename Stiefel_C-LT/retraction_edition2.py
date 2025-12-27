# import torch
# import torch.nn as nn
# from torch.autograd import Variable as V
# from torch.autograd import Function


# class Retraction(nn.Module):
#     def __init__(self,lr):
#         super(Retraction, self).__init__()

#         self.beta=lr 
#     def forward(self, inputs, grad,lr):
   
#         P=-lr*grad  #10*64
#         PV=inputs+P
#         temp = PV
         
#         temp_mul=torch.transpose(temp,0,1).mm(temp)

#         e_0,v_0=torch.symeig(temp_mul,eigenvectors=True)
           
#         e_0=e_0.pow(-0.5)
#         temp1=v_0.mm(torch.diag(e_0)).mm(torch.transpose(v_0,0,1))

#         temp=temp.mm(temp1)
#         new_point =temp


#         return new_point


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

        # self.e_0_temp = abs(torch.randn(10).cuda())*1e-6
        # self.v_0_temp = abs(torch.randn(10, 10).cuda())*0.02631579153239727*1e-2


    def forward(self, inputs, grad,lr):

        # new_point=torch.zeros(inputs.shape).cuda()
        # n=inputs.shape[0]
        P=-lr*grad  #10*64
        PV=inputs+P
        temp = PV

    
           
        temp_mul=torch.transpose(temp,0,1).mm(temp)

        # e_0,v_0=torch.symeig(temp_mul,eigenvectors=True)
        e_0,v_0=torch.linalg.eigh(temp_mul)
           

        # e_0=abs(e_0)+ self.e_0_temp
            
        # v_0 = v_0  + self.v_0_temp
           
        e_0=e_0.pow(-0.5)
        temp1=v_0.mm(torch.diag(e_0)).mm(torch.transpose(v_0,0,1))

        temp=temp.mm(temp1)
        new_point =temp


        return new_point
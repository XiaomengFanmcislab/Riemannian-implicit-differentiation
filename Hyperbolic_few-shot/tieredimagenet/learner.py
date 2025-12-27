import  torch
from    torch import nn
from    torch.nn import functional as F
import  numpy as np

from hyptorch.pmath import dist_matrix, expmap0, logmap0, RiemannianBatchNorm, expmap, logmap
from hyptorch.nn import ToPoincare

from controller import Controller
from LSTM_Optimizee_Model import LSTM_Optimizee_Model

def Euclidean_distance(a,b):
    n = a.shape[0]
    m = b.shape[0]
    a = a.unsqueeze(1).expand(n, m, -1)
    b = b.unsqueeze(0).expand(n, m, -1)
    dis = 2*torch.sqrt(((a - b)**2).sum(dim=2))
    return dis



def Euclidean_distance_save(a,b):

    n = a.shape[0]
    m = b.shape[0]
    d=a.shape[1]

    one_a=torch.ones(d,m).cuda()
    one_b=torch.ones(d,n).cuda()

    aa=torch.mm(a*a,one_a)
    bb=torch.mm(b*b,one_b)
    ab=torch.mm(a,b.t())

    dis=aa+bb.t()-2*ab
    dis = 2*torch.sqrt(dis)

    return dis


class Learner(nn.Module):
    """

    """

    def __init__(self, args, config):

        super(Learner, self).__init__()

        self.config = config
        self.args = args

        # this dict contains all tensors needed to be optimized
        w=torch.randn(self.args.n_way,self.args.dim)
        w_norm=torch.norm(w, dim=1, keepdim=True)
        w=w/w_norm

        self.classifier= nn.Parameter( expmap0(w, k=self.args.curvature ) ) 

        self.LSTM_Optimizee= LSTM_Optimizee_Model(self.args, self.args.dim, self.args.outputdim, batchsize_para=self.args.n_way).cuda()


        prepath1='/media/dist2T_1/one_level/fsl_new/pretrain/d640to1_lr0.01_iteration50000_30_3.pth'

        prepath2='/media/dist2T_1/one_level/fsl_new/pretrain/d640to1_Optimizeelr_1_50000_mlstmlr1024.pth'


        checkpoint1 = torch.load(prepath1)
        self.LSTM_Optimizee.load_state_dict(checkpoint1,strict=False)
        checkpoint2 = torch.load(prepath2)
        self.LSTM_Optimizee.load_state_dict(checkpoint2,strict=False)


    def forward(self, input_data, classifier_vars, flag):
        """
        This function can be called by finetunning, however, in finetunning, we dont wish to update
        running_mean/running_var. Thought weights/bias of bn is updated, it has been separated by fast_weights.
        Indeed, to not update running_mean/running_var, we need set update_bn_statistics=False
        but weight/bias will be updated and not dirty initial theta parameters via fast_weiths.
        :param x: [b, 1, 28, 28]
        :param vars:
        :param bn_training: set False to not update
        :return: x, loss, likelihood, kld
        """

        #print('classifier_vars', classifier_vars)      
        if flag == 1:
            classifier_vars = self.classifier
            #print('self.classifier',self.classifier)


        input_data=expmap0(input_data, k=self.args.curvature)

        logit = - (dist_matrix(input_data, classifier_vars, k=self.args.curvature)/self.args.temperature)

        return logit







    def zero_grad(self, vars):
        """

        :param vars:
        :return:
        """
        with torch.no_grad():
            for p in vars:
                if p.grad is not None:
                    p.grad.zero_()


    def classifier_parameters(self):
        return self.classifier




    def trainable_parameters(self):
        """
        Returns an iterator over the trainable parameters of the model.
        """
        for param in self.parameters():
            if param.requires_grad:
                yield param

#('block' input_channel,output_channel,kernelsize,stride=1,padding=0,component_num,specific_num,max_pool, No.layer)
#('distance',w,h,compoent_num,all_channel,class_num)

'''
config = [
    ('block', [3, 32, 3, 1, 0, 8, 4, 2, '1']),
    ('block', [32, 32, 3, 1, 0, 8, 4, 2, '2']),
    ('block', [32, 32, 3, 1, 0, 8, 4, 2, '3']),
    ('block', [32, 32, 3, 1, 0, 8, 4, 2, '4']),
    ('distance', [3, 3, 8, 32, 5])
]

model = Learner(config)
model = model.cuda()
input_data=torch.rand(32,3,84,84).cuda()
#input_data=F.normalize(input_data,1)
label = torch.arange(4).repeat(8).cuda()
labels= label.type(torch.cuda.LongTensor).cuda()

logits=model(input_data,specific_vars=None, shared_vars=None, bn_training=True)
print('logits',logits)
loss=F.cross_entropy(logits, labels)
print('loss',loss)


specific_parameters_grad = torch.autograd.grad(loss, model.specific_parameters())
print('specific_parameters_grad',specific_parameters_grad)
specific_parameters_fast_weights = list(map(lambda p: p[1] - 0.0001 * p[0], zip(specific_parameters_grad, model.specific_parameters())))
#print('shared_parameters_fast_weights',shared_parameters_fast_weights)
'''

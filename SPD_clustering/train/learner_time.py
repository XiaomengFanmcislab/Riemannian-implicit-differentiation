import torch
import torch.nn as nn
from torch.autograd import Variable 
import time


from models.EigLayer import EigLayer
from models.m_log import M_Log

from models.m_exp import M_Exp
from retraction import Retraction
import numpy as np
eiglayer1=EigLayer()
mlog=M_Log()



eiglayer1=EigLayer()
mlog=M_Log()
mexp=M_Exp()



def f_acc(inputs1,M):

    p=torch.zeros(inputs1.shape[0],M.shape[0]).cuda()

    for i in range(inputs1.shape[0]):
        for j in range(M.shape[0]):
            AIM=torch.mm(torch.mm(inputs1[i],M[j]),inputs1[i])
            AIM=torch.unsqueeze(AIM,0)
            M_S,M_U=eiglayer1(AIM)
            M_Sl=mlog(M_S)
            AIM=torch.matmul(torch.matmul(M_U,M_Sl),M_U.permute(0,2,1))
            #print('AIM',AIM.shape)
            p[i,j]=torch.sum(torch.sum(torch.pow(AIM,2),2),1)
    
    return p



def accuracy(test_loader,M):

    test_label=torch.zeros(640).cuda()

    similar_matrix=torch.zeros(20,640).cuda()


    for j, data in enumerate(test_loader, 0):
        inputs, labels = data
        test_inputs = Variable(inputs).cuda()
        test_labels = Variable(labels).cuda()
        test_label[j]=test_labels

        # print('test num',j)

    
        embed_feat = f_acc(test_inputs,M)
        #print('embed_feat',embed_feat.shape)
        similar_matrix [:,j] = embed_feat
        #print('similar_matrix',similar_matrix)


    np_test_label=test_label.cpu().detach().numpy()
    # print('np_test_label',np_test_label)
    sorted, indices = torch.sort(similar_matrix,0)
    np_indices=(indices+1).cpu().detach().numpy()
    correctNum = ((((np_test_label - np_indices[0,:]))==0).nonzero())[0].shape[0]
    split_accuracy = float(correctNum)/float(np_test_label.shape[0])
    print('final accuracy',split_accuracy)



def f(inputs,M,label):

    n=inputs.shape[0]
    loss=0
    for i in range(n):
        l=label[i]-1
        AIM=torch.mm(torch.mm(inputs[i],M[l]),inputs[i])
        AIM=torch.unsqueeze(AIM,0)
        M_S,M_U=eiglayer1(AIM)
        M_Sl=mlog(M_S)

        AIM=torch.matmul(torch.matmul(M_U,M_Sl),M_U.permute(0,2,1))

        p=torch.sum(torch.sum(torch.pow(AIM,2),2),1)
        loss=loss+torch.mean(p)
    loss=loss/n
    return loss




class Learner( object ):
    def __init__(self, DIM, batchsize_para,  optimizee, train_steps ,  
                                            retain_graph_flag=False,
                                            reset_theta = False ,
                                            reset_function_from_IID_distirbution = True):
        self.optimizee = optimizee
        self.beta=1
        self.train_steps = train_steps
        self.retain_graph_flag = retain_graph_flag
        self.reset_theta = reset_theta
        self.reset_function_from_IID_distirbution = reset_function_from_IID_distirbution  
        self.state = None


        self.DIM=DIM
        self.batchsize_para=batchsize_para
        self.retraction=Retraction(1)

        for parameters in optimizee.parameters():
            print(torch.sum(parameters))

        self.M=torch.randn(self.batchsize_para,self.DIM, self.DIM)
        for i in range(self.batchsize_para):
   
            self.M[i]=torch.eye(self.DIM)

        self.M=self.M.cuda()
        self.M.requires_grad=True

        self.P_tangent=torch.zeros(self.batchsize_para,self.DIM, self.DIM).cuda()



        
            
    def Reset_Or_Reuse(self ,num_roll, M, P_tangent, state):


        reset_theta =self.reset_theta
        reset_function_from_IID_distirbution = self.reset_function_from_IID_distirbution

       
        if num_roll == 0 and reset_theta == True:
            M=torch.randn(self.batchsize_para,self.DIM, self.DIM)
            for i in range(self.batchsize_para):
                M[i]=torch.eye(self.DIM)
            
        if num_roll == 0:
            state = None
            P_tangent=torch.zeros(self.batchsize_para,self.DIM, self.DIM).cuda()
            
        M = M.cuda()
        M.requires_grad=True

        return M, P_tangent,state
          
            
    def __call__(self, train_loader,num_roll=0) : 

        print('******************************************')
        M, P_tangent, state =  self.Reset_Or_Reuse( num_roll, self.M, self.P_tangent, self.state )
        self.global_loss_graph = 0
        optimizee = self.optimizee
        # params = list(optimizee.named_parameters())
        # print(params)


        count=0
        break_flag=False
        flag=False
        X = [] 
        Y = []
        epoches = 70
        break_flag = False
        while(1):
            ct=time.time()
            localtime = time.localtime(ct) 
            data_head=time.strftime("%Y-%m-%d %H:%M:%S",localtime)
            data_secs=(ct-int(ct))*1000
            time_stamp="%s.%03d"%(data_head,data_secs)
            print('count',count,'localtime',time_stamp)


            for j, data in enumerate(train_loader, 0):


                inputs, labels = data
                inputs = Variable(inputs.cuda())
                labels = Variable(labels).cuda()
                loss = f(inputs,M,labels)
                # localtime = time.asctime( time.localtime(time.time()) )
                ct=time.time()
                localtime = time.localtime(ct) 
                data_head=time.strftime("%Y-%m-%d %H:%M:%S",localtime)
                data_secs=(ct-int(ct))*1000
                time_stamp="%s.%03d"%(data_head,data_secs)
                print('localtime_optimer_start',time_stamp)
                loss.backward() 

                



                lr, update, state = optimizee(M.grad, state)
                # lr = lr*0.1
                update=update+M.grad
                M.grad.data.zero_()
                update_R=torch.matmul(torch.matmul(M, (update+update.permute(0,2,1))/2),M)
                # print('---------------------------')
                flag, M = self.retraction(M,update_R, lr)

                ct=time.time()
                localtime = time.localtime(ct) 
                data_head=time.strftime("%Y-%m-%d %H:%M:%S",localtime)
                data_secs=(ct-int(ct))*1000
                time_stamp="%s.%03d"%(data_head,data_secs)
                print('localtime_optimer_end',time_stamp)



                state = (state[0].detach(),state[1].detach(),state[2].detach(),state[3].detach())
                M = M.detach()
                # if count>60:
                #     accuracy(test_loader, M)
                M.requires_grad = True
                # M.retain_grad()


                count=count+1
                total_loss=0
                for k, subdata in enumerate(train_loader, 0):
                    inputs, labels = subdata
                    inputs = Variable(inputs.cuda())
                    labels = Variable(labels).cuda()

                    loss = f(inputs,M,labels)
                    total_loss += loss.detach()
                # print('count',count,'total loss',total_loss)  
                X.append(count)
                Y.append(total_loss)

                if count>=epoches:
                    break_flag = True
                    break


                ct=time.time()
                localtime = time.localtime(ct) 
                data_head=time.strftime("%Y-%m-%d %H:%M:%S",localtime)
                data_secs=(ct-int(ct))*1000
                time_stamp="%s.%03d"%(data_head,data_secs)
                count = count + 1
                print('count',count,'localtime',time_stamp)
            
            if break_flag == True:
                break

        np.save('/home/mcislab/fxm/SPD/Learning-to-optimize-on-SPD-manifolds-master/result/pes_600_50_X.npy', X)
        np.save('/home/mcislab/fxm/SPD/Learning-to-optimize-on-SPD-manifolds-master/result/pes_600_50_Y.npy', Y)








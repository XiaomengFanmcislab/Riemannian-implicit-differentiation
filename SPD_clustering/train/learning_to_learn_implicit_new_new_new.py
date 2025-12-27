import torch
import torch.nn as nn
from torch.autograd import Variable
from timeit import default_timer as timer
import time
import math, random
import numpy as np

from ReplyBuffer import ReplayBuffer
from models.EigLayer import EigLayer
from models.EigLayer_loss import EigLayer_loss
from models.m_exp import M_Exp
from models.m_log import M_Log

from retraction import Retraction

eiglayer1=EigLayer()
eiglayer_loss=EigLayer_loss()
mlog=M_Log()
mexp=M_Exp()
retraction=Retraction(1)

def f(inputs,M,label,sample_num):
    '''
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
    '''

    n=inputs.shape[0]
    loss=0
    for i in range(n):
        l=label[i]-1
        for j in range(sample_num):
            
            AIM=torch.mm(torch.mm(inputs[i],M[l*sample_num+j]),inputs[i])
            AIM=torch.unsqueeze(AIM,0)
            M_S,M_U=eiglayer_loss(AIM)
            M_Sl=mlog(M_S)
            AIM=torch.matmul(torch.matmul(M_U,M_Sl),M_U.permute(0,2,1))
            
            #AIM=inputs[i]-M[l*sample_num+j]
            #AIM=torch.unsqueeze(AIM,0)

            p=torch.sum(torch.sum(torch.pow(AIM,2),2),1)
            loss=loss+torch.mean(p)
    loss=loss/(n*sample_num)
    return loss


def f_phi(inputs,labels, M, optimizee, state,opt):

    loss_temp = f(inputs, M,labels,opt.sample_num)
    g_temp = torch.autograd.grad(loss_temp, M)[0]

  

    lr, update, state = optimizee(g_temp, state)
    update = update + g_temp
    
    lr = abs(lr)
    lr = lr/(1/opt.hand_optimizer_lr)

    # update = update  + g_temp


    update_R=torch.matmul(torch.matmul(M, (update+update.permute(0,2,1))/2),M)
    update_R = -update_R*lr

    return update_R


def Observe_function(opt, hand_optimizee, train_loader):
    DIM=opt.DIM
    batchsize_para=opt.batchsize_para
    Observe=opt.Observe
    outer_count = 0
    outer_step = 5
    
    RB_list=[]
    for i in range(opt.category_num):
        RB=ReplayBuffer(opt.Content*opt.sample_num)  
        RB_list.append(RB)

    for II in range(outer_step):
        while(1):
            count=1
            outer_break = True
            inner_break = False


            
            M=torch.randn(batchsize_para,DIM, DIM).cuda()
            M_element_number = M.shape[0]*M.shape[1]*M.shape[2]
            for k in range(batchsize_para):
                M[k]=torch.eye(DIM).cuda()

            state = (torch.zeros(batchsize_para,DIM,DIM).cuda(),
                                     torch.zeros(batchsize_para,DIM,DIM).cuda(),
                                     torch.zeros(batchsize_para,DIM,DIM).cuda(),
                                     torch.zeros(batchsize_para,DIM,DIM).cuda(),
                                     ) 
            iteration=torch.zeros(batchsize_para)
            M = Variable(M)
            M.requires_grad=True


            for i in range(Observe):
                print ('observe finish',count)

                break_flag=False

                for j, data in enumerate(train_loader, 0):
                    inputs, labels = data
                    inputs = Variable(inputs.cuda())
                    labels = Variable(labels).cuda()
                    M = Variable(M)
                    M.requires_grad = True
                    
                    loss = f(inputs,M,labels,opt.sample_num)
                    # loss.backward()
                    g = torch.autograd.grad(loss, M, retain_graph = True)[0]
                    
                    gradient_norm = torch.norm(g)
                    gradient_norm = gradient_norm**2
                    gradient_norm = gradient_norm/M_element_number

                    print('count:{}, loss:{}, g:{}'.format(count, loss, gradient_norm))
                    
                    if np.isnan(gradient_norm.detach().cpu().numpy()):
                        inner_break = True
                        outer_break = False
                        print('NAN ERROR')

                    if inner_break == True:
                        break

                    

                    M, state = hand_optimizee(g, M, state)
                    iteration=iteration+1
                    # print('M', M)
                    state = (state[0].detach(),state[1].detach(),state[2].detach(),state[3].detach())
                    M=M.detach()
                    if count>=15:
                        num=0
                        for k in range(opt.category_num):
                            for l in range(opt.sample_num):
                                RB_list[k].push((state[0][num],state[1][num],state[2][num],state[3][num]),M[num],iteration[num])
                                num=num+1

                    M.requires_grad=True

                    

                    count=count+1
                    print ('loss',loss)
                    print ('observe finish',count)
                    localtime = time.asctime( time.localtime(time.time()) )
                    print ("local time", localtime)

                    if count==Observe:
                        break_flag=True
                        break
                if break_flag==True:
                    break  

                if inner_break == True:
                    break
            if outer_break == True:
                break
    for i in range(opt.category_num):
        RB_list[i].shuffle()
    return RB_list

def Hessian_vector_product(M, vector, inputs, labels, sample_num):
    loss = f(inputs, M, labels, sample_num)
    grad_M = torch.autograd.grad(loss, M,  create_graph=True, retain_graph =True)[0]
    vec = vector.cuda()

    h = torch.sum(grad_M * vec)
    hvp = torch.autograd.grad(h, M)[0]
    
    return hvp

def optimizee_loss(optimizer):
    ##这个loss并不会用于训练，而是用于将参数的grad转为非none##
    optimizer_param_sum = 0

    for param in optimizer.parameters():
        optimizer_param_sum = optimizer_param_sum + torch.norm(param)
    return optimizer_param_sum

def adjust_learning_rate(optimizer, decay_rate):
    for param_group in optimizer.param_groups:
        param_group['lr'] = param_group['lr'] * decay_rate


def Learning_to_learn_global_training(opt,hand_optimizee,optimizee,train_loader):

    
    DIM=opt.DIM
    batchsize_para=opt.batchsize_para
    Observe=opt.Observe
    Epochs=opt.Epochs
    Optimizee_Train_Steps=opt.Optimizee_Train_Steps
    optimizer_lr=opt.optimizer_lr
    Decay=opt.Decay
    Decay_rate=opt.Decay_rate
    Neumann_series = opt.Neumann_series
    Neumann_alpha = opt.Neumann_alpha

    # Imcrement=opt.Imcrement

    #adam_global_optimizer = torch.optim.Adam(optimizee.parameters(),lr = optimizer_lr)
    adam_global_optimizer = torch.optim.Adamax(optimizee.parameters(),lr = optimizer_lr)


    RB_list = Observe_function(opt, hand_optimizee, train_loader)
    # M_old, state_old = Observe_function(opt, hand_optimizee, train_loader)
    
    check_point=optimizee.state_dict()
    check_point2=optimizee.state_dict()
    optimizer_iteration = 0
    for i in range(Epochs): 
        print('\n=======> global training steps: {}'.format(i))
        if i % Decay==0 and i != 0:
            count=count+1
            adjust_learning_rate(adam_global_optimizer, Decay_rate)

       

        if i % opt.savemodel==0 and i != 0:
            if opt.loadpretrain == True:
                torch.save(optimizee.state_dict(), '/home/mcislab/unified/SPD/spd_cluster_new/1450_1000_inner5_observe_15_26_-grad/'+str(i)+'_'+str(opt.optimizer_lr*1000)+'_hand_optimizer_lr'+str(opt.hand_optimizer_lr)+'_Observe'+str(opt.Observe)+'_Epochs'+str(opt.Epochs)+'_Optimizee_Train_Steps'+str(opt.Optimizee_Train_Steps)+'_train_steps'+str(opt.train_steps)+'d5_twoLSTM_Optimizee_lr0.001_iteration10000_nomoment_30_3_d5_twoLSTMtwo_updatestate_Optimizeelr_2_5000'+'.pth')
            if opt.loadpretrain == False:
                torch.save(optimizee.state_dict(), '/home/mcislab/unified/SPD/spd_cluster_new/1450_1000_inner5_observe_15_26_-grad/'+str(i)+'_'+str(opt.optimizer_lr*1000)+'_hand_optimizer_lr'+str(opt.hand_optimizer_lr)+'_Observe'+str(opt.Observe)+'_Epochs'+str(opt.Epochs)+'_Optimizee_Train_Steps'+str(opt.Optimizee_Train_Steps)+'_train_steps'+str(opt.train_steps)+''+'.pth')


       
        
        M=(torch.randn(batchsize_para,DIM, DIM)).cuda()
        state = (torch.zeros(batchsize_para,DIM,DIM).cuda(),
                                torch.zeros(batchsize_para,DIM,DIM).cuda(),
                                torch.zeros(batchsize_para,DIM,DIM).cuda(),
                                torch.zeros(batchsize_para,DIM,DIM).cuda(),
                                ) 
        iteration=torch.zeros(batchsize_para)

        num=0
        for k in range(opt.category_num):
            # print('k', k)
            state_s, M_s, iteration_s= RB_list[k].sample(opt.sample_num)
            for l in range(opt.sample_num):
                M[num]=M_s[l].detach()
                iteration[num]=iteration_s[l].detach()
                state[0][num]=state_s[l][0].detach()
                state[1][num]=state_s[l][1].detach()
                state[2][num]=state_s[l][2].detach()
                state[3][num]=state_s[l][3].detach()
                num=num+1
        M.requires_grad = True
        M.retain_grad()
        
        break_flag=False
        flag=False
        count=0
        # adam_global_optimizer.zero_grad()

        
        while(1):
            for j, data in enumerate(train_loader, 0):

                print('---------------------------------------------------------------------------')
                #print('M',M)
                inputs, labels = data
                inputs = Variable(inputs.cuda())
                labels = Variable(labels).cuda()

                loss_old = f(inputs,M,labels,opt.sample_num)
                
                loss_old.backward(retain_graph=True)
                print('count',count, 'loss', loss_old)
                g = M.grad.detach()

                M_element_number = M.shape[0]*M.shape[1]*M.shape[2]
                gradient_norm = torch.norm(g)

                gradient_norm = gradient_norm**2

                gradient_norm = gradient_norm/M_element_number

                print('optimizer_iteration:{}, count:{},loss:{}'.format(optimizer_iteration ,count,loss_old))
                print('optimizer_iteration:{}, count:{},gradient_norm:{}'.format(optimizer_iteration, count, gradient_norm))
                
                
                if count>= opt.train_steps - 1:
                    M = M.detach()
                    M.requires_grad = True

                    loss_temp = f(inputs, M,labels,opt.sample_num)
                    g_temp = torch.autograd.grad(loss_temp, M, retain_graph = True)[0]

                    update_R = f_phi(inputs,labels, M,  optimizee, state,opt )

                    try:
                        retraction_flag, M_end = retraction(M, update_R, 1)
                    except:
                        print('retraction ERROR')
                        break_flag = True
                        break



                    vector = g_temp.detach().clone()
                    Jacobi_vector = vector
                    vector_temp_list = []

                    for i in range(Neumann_series):
                        vector_temp = torch.autograd.grad(M_end, update_R, grad_outputs = vector, retain_graph = True)[0]

                        # vector_temp_list.append(vector_temp.detach().cpu().numpy())

                        vector_temp = torch.autograd.grad(update_R, M, grad_outputs = vector_temp, retain_graph = True)[0]
                        
                        
                        vector_temp2 = torch.autograd.grad(M_end, M, grad_outputs = vector, retain_graph = True)[0]

                        vector =  Neumann_alpha * (vector_temp+vector_temp2)

                        Jacobi_vector = Jacobi_vector + vector
                    Jacobi_vector_sum = torch.sum(Jacobi_vector).detach().cpu().numpy().tolist()

                    if np.isnan(Jacobi_vector_sum):
                        

                        print('ERROR NAN')

                        time.sleep(5)
                        break_flag = True
                        break
                        # M_old, state_old = Observe_function(opt, hand_optimizee, train_loader)
                        # count = 0
                        # continue

                    vector_M_update = torch.autograd.grad(M_end, update_R, grad_outputs = Jacobi_vector, retain_graph = True)
                    
                    update_R_optimizee = torch.autograd.grad(update_R, optimizee.parameters(), grad_outputs = vector_M_update, retain_graph = True)


                    update_R_optimizee_clone = []
                    for grad_clone in update_R_optimizee:
                        update_R_optimizee_clone.append(grad_clone.detach().clone().cpu())

                    check = 0
                    for p in optimizee.parameters():
                        check = check+1 if type(p.grad) == type(None) else check
                    if check>0:
                        back_loss = optimizee_loss(optimizee)

                        back_loss.backward()
                    nan_flag = False
                    for i,p in enumerate(optimizee.parameters()):
                        if torch.all(np.isnan(update_R_optimizee_clone[i])==0) == False:
                            #代表梯度中间存在nan值
                            print('The gradient has nan, break')
                            print('update_R_optimizee_clone', update_R_optimizee_clone[i])
                            nan_flag = True
                            break
                        p.grad = update_R_optimizee[i]
                    
                    if nan_flag == True:
                        print('ERROR NAN 2222222222222222')
                        time.sleep(5)
                        break_flag = True
                        break


                    params = list(optimizee.named_parameters())
                    (name,network_weight)=params[0]
                    # (name2, network_weight2) = params[1]
                    network_weight_copy=network_weight.clone()
                    # network_weight_copy_2= network_weight2.clone()
                    ##计算optimizee的第一个参数的形状
                    network_weight_shape=network_weight_copy.shape
                    network_weight_length=len(network_weight_shape)
                    network_weight_size=1
                    for l in range(network_weight_length):
                        network_weight_size=network_weight_size*network_weight_shape[l]
                    for i,p in enumerate(optimizee.parameters()):
                        network_weight_grad_copy = p.grad
                        break
                    print('network_weight_grad_copy', network_weight_grad_copy)
                    # print('network_weight_grad_copy2', update_R_optimizee[0])
                    
                    # network_weight_grad_copy = -update_R_optimizee[0]
                    grad_mean = torch.sum(torch.norm(network_weight_grad_copy,p=1,dim=(0))).detach().cpu().numpy().tolist()/network_weight_size
                    print('optimizer_iteration:{}, grad_mean:{}'.format(optimizer_iteration, grad_mean))

                    adam_global_optimizer.step()

                    

                    params = list(optimizee.named_parameters()) 

                    (name,network_weight_after)=params[0]
                    # (name2,network_weight_after2)=params[1]
                    contrast = network_weight_after- network_weight_copy
                    print(contrast)
                    # contrast = network_weight_after2- network_weight_copy_2
                    # print(contrast)
                    loss_con=torch.sum(torch.norm(contrast,p=1,dim=(0))).detach().cpu().numpy().tolist()/network_weight_size
                    

                    print('optimizer_iteration:{}, contrast:{}'.format(optimizer_iteration,loss_con))
                    optimizer_iteration = optimizer_iteration + 1
                    break_flag = True

                    break
                else:
                    with torch.no_grad():


                        lr, update, state = optimizee(M.grad, state)
               

                        M.grad.data.zero_()

                        update_R=torch.matmul(torch.matmul(M, (update+update.permute(0,2,1))/2),M)

                        update_R = -update_R*lr
                        print('lr',(torch.sum(lr)/(lr.shape[0])))

                        # lr_clone_sum = torch.sum(lr)
                        # lr_clone_sum = lr_clone_sum.detach().cpu()
                        # if 



                        try:
                            retraction_flag, M_new = retraction(M,update_R,1)
                        except:
                            print('retraction ERROR')
                            break_flag = True
                            break

                        print('old loss',loss_old)
                        localtime = time.asctime( time.localtime(time.time()) )
                        print ("local time", localtime)

                        M = M.detach()
                        M = M_new
                        M = Variable(M)
                        M.requires_grad = True

     
                count=count+1

            if break_flag==True:
                break 

        if optimizer_iteration % opt.observe_reset==0 and optimizer_iteration !=0:
            print('Reset the weight of optimizer')
            print('optimizer_iteration:{}'.format(optimizer_iteration))
            RB_list = Observe_function(opt, hand_optimizee, train_loader)
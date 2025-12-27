import torch
import torch.nn as nn
from torch.autograd import Variable
from timeit import default_timer as timer
import time
import math, random
import numpy as np


from losses.LOSS import ContrastiveLoss
from ReplyBuffer import ReplayBuffer
from retraction import Retraction

retraction=Retraction(1)





def f(inputs,M):
    
    X=torch.matmul(M,M.permute(0,2,1))
    X2=torch.matmul(X,inputs)
  
    L=torch.norm(inputs-X2,dim=1).pow(2)
    #print('L',torch.norm(inputs-X2,dim=1).shape)
    L=torch.sum(L)

    return L

def optimizee_loss(optimizer):
    ##这个loss并不会用于训练，而是用于将参数的grad转为非none##
    optimizer_param_sum = 0

    for param in optimizer.parameters():
        optimizer_param_sum = optimizer_param_sum + torch.norm(param)
    return optimizer_param_sum

def Hessian_vector_product(M, vector,inputs):
    """
    Performs hessian vector product on the train set in task with the provided vector
    """
    
    # inputs_clone = inputs.clone()
    # labels_clone = labels.clone()
    loss = f(inputs, M)
    grad_M = torch.autograd.grad(loss, M, create_graph=True, retain_graph =True)[0]
    # flat_grad = torch.cat([g.contiguous().view(-1) for g in grad_ft])
    vec = vector.cuda()
    h = torch.sum(grad_M * vec)
    hvp = torch.autograd.grad(h, M)[0]
    
    return hvp

def f_phi(inputs, M, optimizee, state,opt ):
    loss = f(inputs, M)
    g_temp = torch.autograd.grad(loss, M, retain_graph = True)[0]

    lr, update, state = optimizee(g_temp, state)

    lr = abs(lr)
    lr = lr/(1/opt.hand_optimizer_lr)
    # update_sum = sum(sum(sum(update)))
    # update_sum.backward(retain_graph = True)
    update = update+g_temp

    # update = -update*lr
    # update_R_optimizee = torch.autograd.grad(update, optimizee.parameters(), grad_outputs = torch.ones_like(update), retain_graph = True)
    
    update_R=update-torch.matmul(torch.matmul(M,M.permute(0,2,1)),update)
    update_R = -update_R*lr
    return update_R


def loss_ours(inputs, update_R):
    our_loss = torch.norm(inputs - retraction(inputs, update_R, 1))

    return our_loss



def Observe_function(opt, hand_optimizee, train_loader):
    DIM=opt.DIM
    outputDIM=opt.outputDIM
    batchsize_para=opt.batchsize_para
    Observe=opt.Observe
    batchsize_data = opt.batchsize_data
    RB=ReplayBuffer(1000*batchsize_para)

    Square=torch.eye(DIM)

    print('Observe', Observe)
    while(1):
        count=1
        outer_break = True
        inner_break = False

        M=torch.randn(batchsize_para,DIM, outputDIM).cuda()
        M_element_number = M.shape[0]*M.shape[1]*M.shape[2]
        for k in range(batchsize_para):
            #print('before MtM', torch.mm(M[k].t(),M[k]))
            nn.init.orthogonal_(M[k])
        # M=torch.randn(batchsize_para,DIM, outputDIM).cuda()
        state = (torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                                         torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                                         torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                                         torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                                         ) 
                
        M.requires_grad=True
        iteration=torch.zeros(batchsize_para)
        # RB.push(state,M,iteration)  

        for i in range(Observe):
                 
            
            print ('observe finish',count)

            break_flag=False
            for j, data in enumerate(train_loader, 0):
                inputs, labels = data
                inputs = Variable(inputs.cuda())
                labels = Variable(labels).cuda()
                inputs=inputs.view(batchsize_para,inputs.shape[0]//batchsize_para,-1)
                labels=labels.view(batchsize_para,labels.shape[0]//batchsize_para)
                inputs=inputs.permute(0,2,1)
                loss = f(inputs,M)

                loss.backward()

                g = M.grad.detach()
                gradient_norm = torch.norm(g)
                gradient_norm = gradient_norm**2
                gradient_norm = gradient_norm/M_element_number

                print('count:{}, loss:{}, g:{}'.format(count, loss/batchsize_data, gradient_norm))
                
                if np.isnan(gradient_norm.detach().cpu().numpy()):
                    inner_break = True
                    outer_break = False
                    print('NAN ERROR')

                if inner_break == True:
                    break

                try:  
                    M, state = hand_optimizee(M.grad, M, state)
                except:
                    inner_break = True
                    outer_break = False
                    print('SVD error')
                    break

                    
                print('-------------------------')


                state = (state[0].detach(),state[1].detach(),state[2].detach(),state[3].detach())
                M=M.detach()
                # M.retain_grad()
                M.requires_grad=True

                if count>1500:
                    RB.push(state, M, iteration)


                count=count+1
                print ('loss',loss/batchsize_data)
                print ('observe finish',count)
                localtime = time.asctime( time.localtime(time.time()) )

                if count==Observe:
                    break_flag=True
                    break
            if inner_break == True:
                break

            if break_flag==True:
                break             
        
        if outer_break == True:
            break
        RB.shuffle()
    return RB





def adjust_learning_rate(optimizer, decay_rate):
    for param_group in optimizer.param_groups:
        param_group['lr'] = param_group['lr'] * decay_rate


def Learning_to_learn_global_training(opt,hand_optimizee,optimizee,train_loader):

    DIM=opt.DIM
    outputDIM=opt.outputDIM
    batchsize_para=opt.batchsize_para
    batchsize_data = opt.batchsize_data
    Observe=opt.Observe
    Epochs=opt.Epochs
    Optimizee_Train_Steps=opt.Optimizee_Train_Steps
    optimizer_lr=opt.optimizer_lr
    Decay=opt.Decay
    Decay_rate=opt.Decay_rate
    Imcrement=opt.Imcrement
    Neumann_alpha = opt.Neumann_alpha
    Neumann_series = opt.Neumann_series

    #adam_global_optimizer = torch.optim.Adam(optimizee.parameters(),lr = optimizer_lr)
    adam_global_optimizer = torch.optim.Adamax(optimizee.parameters(),lr = optimizer_lr)

    RB = Observe_function(opt, hand_optimizee, train_loader)


    check_point=optimizee.state_dict()
    check_point2=optimizee.state_dict()
    check_point3=optimizee.state_dict()
    optimizer_iteration = 0
    optimizer_update = 0
    for i in range(Epochs): 
        print('\n=======> global training steps: {}'.format(i))
        if (i+1) % Decay==0 and (i+1) != 0:
            count=count+1
            adjust_learning_rate(adam_global_optimizer, Decay_rate)

        if opt.Imcrementflag==True:
            if (i+1) % Imcrement==0 and (i+1) != 0:
                Optimizee_Train_Steps=Optimizee_Train_Steps+50

        if (i+1) % opt.modelsave==0 and (i+1) != 0:
            if opt.Pretrain==True:
                torch.save(optimizee.state_dict(), '/home/mcislab/unified/grassmann/PCA_implicit/observe1500_2000_outer_0.000005/'+'new_new'+str(5999+i)+'_'+str(opt.optimizer_lr*1000)+'_Decay'+str(opt.Decay)+'_Observe'+str(opt.Observe)+'_Epochs'+str(opt.Epochs)+'_Optimizee_Train_Steps'+str(opt.Optimizee_Train_Steps)+'_train_steps'+str(opt.train_steps)+'_hand_optimizer_lr'+str(opt.hand_optimizer_lr)+'.pth')
            else:
                torch.save(optimizee.state_dict(), '/home/mcislab/unified/grassmann/PCA_implicit/observe1500_2000_outer_0.000005/'+'new_new'+str(5999+i)+'_'+str(opt.optimizer_lr*1000)+'_Decay'+str(opt.Decay)+'_Observe'+str(opt.Observe)+'_Epochs'+str(opt.Epochs)+'_Optimizee_Train_Steps'+str(opt.Optimizee_Train_Steps)+'_train_steps'+str(opt.train_steps)+'_hand_optimizer_lr'+str(opt.hand_optimizer_lr)+'nopretrain_newlr_meanvar_devide2'+'.pth')


        
        # M.retain_grad()
        state, M, iteration = RB.sample(batchsize_para)
        state = (state[0].detach(), state[1].detach(), state[2].detach(), state[3].detach())
        M = M.detach()
        M = Variable(M)
        M.requires_grad = True
        
        flag=False
        break_flag=False
        count=0
        # adam_global_optimizer.zero_grad()
        NAN_error = False
        t0 = time.time()
        localtime = time.asctime( time.localtime(time.time()) )
        while(1):
            for j, data in enumerate(train_loader, 0):
                print('---------------------------------------------------------------------------')
                #print('M',M)
                inputs, labels = data
                inputs = Variable(inputs.cuda())
                labels = Variable(labels).cuda()
                inputs=inputs.view(batchsize_para,inputs.shape[0]//batchsize_para,-1)
                labels=labels.view(batchsize_para,labels.shape[0]//batchsize_para)

                inputs=inputs.permute(0,2,1)

                f_phi_update = f_phi(inputs, M,  optimizee, state,opt )
                ours_loss_update = loss_ours(M, f_phi_update)
                print('ours_loss_update', ours_loss_update)

                m_gradient = torch.autograd.grad(ours_loss_update, M)[0].detach()

                

                if count >= opt.train_steps - 1:
                    M = M.detach()
                    M.requires_grad = True
                    # validation_loss = f(inputs,M)
                    # M_validation_gradient = torch.autograd.grad(validation_loss, M, retain_graph = True)

                    # M_validation_gradient_data = M_validation_gradient[0].data.detach()

                    # vector = M_validation_gradient_data

                    loss_temp = f(inputs, M)
                    g_temp = torch.autograd.grad(loss_temp, M)[0]



                    
                    update_R = f_phi(inputs, M,  optimizee, state,opt )
                    
                    # update_R_optimizee = torch.autograd.grad(update_R, optimizee.parameters(), grad_outputs = torch.ones_like(update_R), retain_graph = True)
                    try:
                        M_end = retraction(M, update_R, 1)
                    except:
                        print('SVD ERROR')
                        break_flag = True
                        break
                    # loss_temp = f(inputs, M_end)
                    # loss_temp.backward(retain_graph = True)
                    # for p in optimizee.parameters():
                    #     print('gradient_norm')
                    #     print(p.grad)

                    # update_R_sum = sum(sum(sum(update_R)))
                    # update_R_sum.backward(retain_graph  =True)
                    # update_R_optimizee = torch.autograd.grad(update_R, optimizee.parameters(), grad_outputs = torch.ones_like(update_R), retain_graph = True)
                    

                    vector = g_temp.detach().clone()
                    Jacobi_vector = vector
                    vector_temp_list = []

                    for i in range(Neumann_series):
                        vector_temp = torch.autograd.grad(M_end, update_R, grad_outputs = vector, retain_graph = True)[0]

                        # vector_temp_list.append(vector_temp.detach().cpu().numpy())

                        vector_temp = torch.autograd.grad(update_R, M, grad_outputs = vector_temp, retain_graph = True)[0]
                        
                        
                        vector_temp2 = torch.autograd.grad(M_end, M, grad_outputs = vector, retain_graph = True)[0]

                        vector = Neumann_alpha * (vector_temp+vector_temp2)

                        Jacobi_vector = Jacobi_vector + vector
                    Jacobi_vector_sum = torch.sum(Jacobi_vector).detach().cpu().numpy().tolist()

                    if np.isnan(Jacobi_vector_sum):
                        vector_temp_len = len(vector_temp_list)

                        for len_i in vector_temp_list:
                            print(len_i)

                        print('ERROR NAN')

                        time.sleep(5)
                        
                        break_flag = True
                        break

                    vector_M_update = torch.autograd.grad(M_end, update_R, grad_outputs = Jacobi_vector, retain_graph = True)
                    
                    update_R_optimizee = torch.autograd.grad(update_R, optimizee.parameters(), grad_outputs = vector_M_update, retain_graph = True)

                    check = 0
                    for p in optimizee.parameters():
                        check = check+1 if type(p.grad) == type(None) else check
                    if check>0:
                        back_loss = optimizee_loss(optimizee)

                        back_loss.backward()
                    for i,p in enumerate(optimizee.parameters()):
                        p.grad = update_R_optimizee[i]

                    params = list(optimizee.named_parameters())
                    (name,network_weight)=params[0]
                    network_weight_copy=network_weight.clone()
                    ##计算optimizee的第一个参数的形状
                    network_weight_shape=network_weight_copy.shape
                    network_weight_length=len(network_weight_shape)
                    network_weight_size=1
                    for l in range(network_weight_length):
                        network_weight_size=network_weight_size*network_weight_shape[l]

                    network_weight_grad_copy = -update_R_optimizee[0]
                    grad_mean = torch.sum(torch.norm(network_weight_grad_copy,p=1,dim=(0))).detach().cpu().numpy().tolist()/network_weight_size
                    print('optimizer_iteration:{}, grad_mean:{}'.format(optimizer_iteration, grad_mean))


                    adam_global_optimizer.step()
                    params = list(optimizee.named_parameters()) 

                    (name,network_weight_after)=params[0]
                    contrast = network_weight_after- network_weight_copy
                    loss_con=torch.sum(torch.norm(contrast,p=1,dim=(0))).detach().cpu().numpy().tolist()/network_weight_size
                    

                    print('optimizer_iteration:{}, contrast:{}'.format(optimizer_iteration,loss_con))
                    optimizer_iteration = optimizer_iteration + 1
                    break_flag = True

                    break

                else:
                    with torch.no_grad():

                        update_R=m_gradient-torch.matmul(torch.matmul(M,M.permute(0,2,1)),m_gradient)
                        update_R = -1*update_R*1e-6

                        try:
                            M = retraction(M,update_R,1)
                        except:
                            print('ERROR')
                            break_flag = True
                            break

                        M = M.detach()
                        M.requires_grad = True


                count=count+1
                print('count',count, 'break_flag', break_flag)
            print('break_flag', break_flag)
            if break_flag == True:
                print('-----------------------')
                break
        print(time.time()-t0)
        localtime_end = time.asctime( time.localtime(time.time()) )
        print ("local time", localtime)
        print ("local time", localtime_end)
        if optimizer_iteration % opt.observe_reset==0 and optimizer_iteration !=0:
            print('Reset the weight of optimizer')
            print('optimizer_iteration:{}'.format(optimizer_iteration))
            RB = Observe_function(opt, hand_optimizee, train_loader)

        # if NAN_error == True:
        #     M, state = Observe_function(opt, hand_optimizee, train_loader)

        if flag==False:
            check_point=check_point2
            check_point2=check_point3
            check_point3=optimizee.state_dict()         
        else:
            print('=====>eigenvalue break, reloading check_point')
            optimizee.load_state_dict(check_point)

        
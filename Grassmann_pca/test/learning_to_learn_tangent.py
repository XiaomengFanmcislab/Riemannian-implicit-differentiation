import torch
import torch.nn as nn
from torch.autograd import Variable
from timeit import default_timer as timer
import time
import math, random

from losses.LOSS import ContrastiveLoss
from ReplyBuffer import ReplayBuffer
from retraction_edition2 import Retraction

retraction=Retraction(1)


criterion = nn.CrossEntropyLoss()


def f(inputs,M):


    X=torch.matmul(M.permute(0,2,1),inputs)

    return X

def compute_loss(M, data,  batchsize_para):
    inputs, labels = data
    inputs_clone = inputs.clone().cuda()
    labels_clone = labels.clone().cuda()

    inputs_clone = inputs_clone.contiguous().view(batchsize_para, inputs_clone.shape[0]//batchsize_para,-1)
    inputs_clone = inputs_clone.permute(0,2,1)
    
    output = f(inputs_clone, M)
    output = output.permute(0,2,1)
    output = torch.reshape(output, (output.shape[0]*output.shape[1],output.shape[2]) )
    labels_clone = labels_clone - 1
    loss = criterion(output, labels_clone)

    return loss

def optimizee_loss(optimizer):
    ##这个loss并不会用于训练，而是用于将参数的grad转为非none##
    optimizer_param_sum = 0

    for param in optimizer.parameters():
        optimizer_param_sum = optimizer_param_sum + torch.norm(param)
    return optimizer_param_sum


def adjust_learning_rate(optimizer, decay_rate):
    for param_group in optimizer.param_groups:
        param_group['lr'] = param_group['lr'] * decay_rate


def Hessian_vector_product(M, vector,data, batchsize_para):
    """
    Performs hessian vector product on the train set in task with the provided vector
    """
    inputs, labels = data
    # inputs_clone = inputs.clone()
    # labels_clone = labels.clone()
    loss = compute_loss(M, data, batchsize_para)
    grad_M = torch.autograd.grad(loss, M, create_graph=True, retain_graph =True)[0]
    # flat_grad = torch.cat([g.contiguous().view(-1) for g in grad_ft])
    vec = vector.cuda()
    h = torch.sum(grad_M * vec)
    hvp = torch.autograd.grad(h, M)[0]
    
    return hvp

def Observe_function(opt, hand_optimizee, train_loader):

    DIM=opt.DIM
    outputDIM=opt.outputDIM
    batchsize_para=opt.batchsize_para
    Observe=opt.Observe
    M=torch.randn(batchsize_para,DIM, outputDIM).cuda()
    for k in range(batchsize_para):
        nn.init.orthogonal_(M[k])

    M_element_number = M.shape[0]*M.shape[1]*M.shape[2]
    state = (torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                             torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                             torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                             torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                             )
    M.requires_grad=True

    count=1
    print ('observe finish',count)

    for i in range(Observe):
        

        break_flag=False
        for j, data in enumerate(train_loader, 0):
            inputs, labels = data
            inputs = Variable(inputs.cuda())
            labels = Variable(labels).cuda()
            inputs=inputs.view(batchsize_para,inputs.shape[0]//batchsize_para,-1)
            #labels=labels.view(batchsize_para,labels.shape[0]//batchsize_para,-1)
            inputs=inputs.permute(0,2,1)

            output = f(inputs,M)
            output=output.permute(0,2,1)
            output=torch.reshape(output, (output.shape[0]*output.shape[1],output.shape[2]) )
            #labels=torch.reshape(labels, (labels.shape[0]*labels.shape[1]) )
            labels=labels-1
            loss = criterion(output, labels)


            loss.backward()
            g = M.grad.detach()
            gradient_norm = torch.norm(g)
            gradient_norm = gradient_norm**2
            gradient_norm = gradient_norm/M_element_number

            print('count:{}, gradient_norm:{}'.format(count, gradient_norm))
            M, state = hand_optimizee(M.grad, M, state)

            print('-------------------------')
            #print('MtM', torch.mm(M[k].t(),M[k]))


            state = (state[0].detach(),state[1].detach(),state[2].detach(),state[3].detach())
            M=M.detach()
            
            M.requires_grad=True
            M.retain_grad()


            
            count=count+1
            print ('loss',loss)
            print ('observe finish',count)
            localtime = time.asctime( time.localtime(time.time()) )

            if count==Observe:
                break_flag=True
                break
        if break_flag==True:
            break             
    return M, state


def Learning_to_learn_global_training(opt,hand_optimizee,optimizee,train_loader):

    DIM=opt.DIM
    outputDIM=opt.outputDIM
    batchsize_para=opt.batchsize_para
    Observe=opt.Observe
    Epochs=opt.Epochs
    Optimizee_Train_Steps=opt.Optimizee_Train_Steps
    optimizer_lr=opt.optimizer_lr
    Decay=opt.Decay
    Decay_rate=opt.Decay_rate
    Imcrement=opt.Imcrement
    Neumann_alpha = opt.Neumann_alpha
    Neumann_series = opt.Neumann_series

    adam_global_optimizer = torch.optim.Adam(optimizee.parameters(),lr = optimizer_lr)
    #adam_global_optimizer = torch.optim.Adamax(optimizee.parameters(),lr = optimizer_lr)

    
    M=torch.randn(batchsize_para,DIM, outputDIM).cuda()
    for k in range(batchsize_para):
        nn.init.orthogonal_(M[k])

    M_element_number = M.shape[0]*M.shape[1]*M.shape[2]
    state = (torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                             torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                             torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                             torch.zeros(batchsize_para,DIM,outputDIM).cuda(),
                             )
    M.requires_grad=True

            
    count=1
    print ('observe finish',count)
    for i in range(Observe):
        

        break_flag=False
        for j, data in enumerate(train_loader, 0):
            inputs, labels = data
            inputs = Variable(inputs.cuda())
            labels = Variable(labels).cuda()
            inputs=inputs.view(batchsize_para,inputs.shape[0]//batchsize_para,-1)
            #labels=labels.view(batchsize_para,labels.shape[0]//batchsize_para,-1)
            inputs=inputs.permute(0,2,1)

            output = f(inputs,M)
            output=output.permute(0,2,1)
            output=torch.reshape(output, (output.shape[0]*output.shape[1],output.shape[2]) )
            #labels=torch.reshape(labels, (labels.shape[0]*labels.shape[1]) )
            labels=labels-1
            loss = criterion(output, labels)


            loss.backward()
            g = M.grad.detach()
            gradient_norm = torch.norm(g)
            gradient_norm = gradient_norm**2
            gradient_norm = gradient_norm/M_element_number

            print('count:{}, gradient_norm:{}'.format(count, gradient_norm))
            M, state = hand_optimizee(M.grad, M, state)

            print('-------------------------')
            #print('MtM', torch.mm(M[k].t(),M[k]))


            state = (state[0].detach(),state[1].detach(),state[2].detach(),state[3].detach())
            M=M.detach()
            
            M.requires_grad=True
            M.retain_grad()


            
            count=count+1
            print ('loss',loss)
            print ('observe finish',count)
            localtime = time.asctime( time.localtime(time.time()) )

            if count==Observe:
                break_flag=True
                break
        if break_flag==True:
            break                         
    
    

    check_point=optimizee.state_dict()
    check_point2=optimizee.state_dict()
    check_point3=optimizee.state_dict()
    optimizer_iteration = 0
    for i in range(Epochs): 
        print('\n=======> global training steps: {}'.format(i))
        if (i+1) % Decay==0 and (i+1) != 0:
            count=count+1
            adjust_learning_rate(adam_global_optimizer, Decay_rate)

        if opt.Imcrementflag==True:
            if (i+1) % Imcrement==0 and (i+1) != 0:
                Optimizee_Train_Steps=Optimizee_Train_Steps+50

        if (i+1) % opt.modelsave==0 and (i+1) != 0:
            print('---------------------------------------------')
            print('save')
            if opt.Pretrain==True:
                torch.save(optimizee.state_dict(), '/media/mcislab/fxm/one_level/meta_metriclearning_face_2lstm_softmax_no_RB/observe1000_inner200_reset100_tangent/'+str(i)+'_'+str(opt.optimizer_lr*1000)+'_Decay'+str(opt.Decay)+'_Observe'+str(opt.Observe)+'_Epochs'+str(opt.Epochs)+'_Optimizee_Train_Steps'+str(opt.Optimizee_Train_Steps)+'_train_steps'+str(opt.train_steps)+'_hand_optimizer_lr'+str(opt.hand_optimizer_lr)+'_lrdim1024.pth')
            else:
                torch.save(optimizee.state_dict(), '/media/mcislab/fxm/one_level/meta_metriclearning_face_2lstm_softmax_no_RB/observe1000_inner200_reset100_tangent/'+str(i)+'_'+str(opt.optimizer_lr*1000)+'_Decay'+str(opt.Decay)+'_Observe'+str(opt.Observe)+'_Epochs'+str(opt.Epochs)+'_Optimizee_Train_Steps'+str(opt.Optimizee_Train_Steps)+'_train_steps'+str(opt.train_steps)+'_hand_optimizer_lr'+str(opt.hand_optimizer_lr)+'nopretrain_newlr_meanvar_devide2'+'.pth')



        
        state = (state[0].detach(),state[1].detach(),state[2].detach(),state[3].detach())
        M=M.detach()
        
        M.requires_grad=True
        M.retain_grad()
        
        
        flag=False
        break_flag=False
        count=0
        adam_global_optimizer.zero_grad()
        while(1):
            for j, data in enumerate(train_loader, 0):
                print('---------------------------------------------------------------------------')

                ct=time.time()
                localtime = time.localtime(ct) 
                data_head=time.strftime("%Y-%m-%d %H:%M:%S",localtime)
                data_secs=(ct-int(ct))*1000
                time_stamp="%s.%03d"%(data_head,data_secs)
                print('count',count,'localtime',time_stamp)

                #print('M',M)
                inputs, labels = data
                inputs = Variable(inputs.cuda())
                labels = Variable(labels).cuda()
                inputs=inputs.view(batchsize_para,inputs.shape[0]//batchsize_para,-1)
                inputs=inputs.permute(0,2,1)
                
                output = f(inputs,M)
                output=output.permute(0,2,1)
                output=torch.reshape(output, (output.shape[0]*output.shape[1],output.shape[2]) )
                labels=labels-1
                loss = criterion(output, labels)

                
                loss.backward()
                g=M.grad.detach()
                M_element_number = M.shape[0]*M.shape[1]*M.shape[2]
                gradient_norm = torch.norm(g)
                gradient_norm = gradient_norm**2
                gradient_norm = gradient_norm/M_element_number
                print('optimizer_iteration:{}, count:{},loss:{}'.format(optimizer_iteration ,count,loss))
                print('optimizer_iteration:{}, count:{},gradient_norm:{}'.format(optimizer_iteration, count, gradient_norm))
               

                if count >= opt.train_steps-1:


                    M.detach() 
                    M.requires_grad= True

                    validation_loss = compute_loss(M, data, batchsize_para)
                    M_validation_gradient = torch.autograd.grad(validation_loss, M, retain_graph=True)

                    M_validation_gradient_data = M_validation_gradient[0].data.detach()
                    vector = M_validation_gradient_data



                    output_temp = f(inputs, M)
                    output_temp = output_temp.permute(0,2,1)
                    output_temp = torch.reshape(output_temp, (output_temp.shape[0]*output_temp.shape[1],output_temp.shape[2]) )
                    loss_temp = criterion(output_temp, labels)
                    # print('count',count,'loss2',loss2)
                    loss_temp.backward(retain_graph = True)
                    g_temp = M.grad
                    g_temp = Variable(g_temp)
                    g_temp.requires_grad = True
                    # g_temp.retain_grad()
                    # g_temp.requires_grad =True
                    ##将梯度映射到切空间中
                    g_temp_sym = torch.matmul(M.permute(0,2,1), g_temp)
                    g_temp_sym = (g_temp_sym+g_temp_sym.permute(0,2,1))/2
                    g_temp_sym_g = torch.matmul(M, g_temp_sym)
                    g_temp_tangent = g_temp - g_temp_sym_g

                    lr, update, state = optimizee(g_temp_tangent, state)
                    lr=lr/(1/opt.hand_optimizer_lr)
                    
                    update=update+g_temp

                    M.grad.data.zero_()
                    PU = torch.matmul(M.permute(0,2,1),update)
                    PU = (PU+PU.permute(0,2,1))/2
                    PPU = torch.matmul(M,PU)
                    update_R = update-PPU
                    update_R = -update_R*lr
                    
                    M_end = retraction(M, update_R, 1)

                    Jacobi_vector = vector

                    # print(vector)
                    for i in range(Neumann_series):
                        vector_temp = torch.autograd.grad(M_end, update_R, grad_outputs = vector, retain_graph = True)[0] #dm/dy   其中y是更新向量，m是更新之后的参数
                        # print('vector_temp111111:{}'.format(torch.sum(vector_temp)))
 
                        vector_temp = torch.autograd.grad(update_R, g_temp, grad_outputs = vector_temp, retain_graph=True)[0]
                        
                        # print('vector_temp22222:{}'.format(torch.sum(vector_temp)))
                        vector_temp = Hessian_vector_product(M, vector_temp, data, opt.batchsize_para)
                        # print('vector_temp33333:{}'.format(torch.sum(vector_temp)))

                        vector_temp2 = torch.autograd.grad(M_end, M, grad_outputs = vector, retain_graph=True)[0]
                        # print('vector_temp21111:{}'.format(torch.sum(vector_temp2)))

                        vector = vector - Neumann_alpha * (vector_temp+vector_temp2)

                        Jacobi_vector = Jacobi_vector + vector
                    
                    # print(Jacobi_vector)
                    vector_M_update = torch.autograd.grad(M_end, update_R, grad_outputs = Jacobi_vector, retain_graph=True)[0]
                    # print(vector_M_update)
                    update_R_optimizee = torch.autograd.grad(update_R, optimizee.parameters(), grad_outputs = vector_M_update)
              

                    # print('The gradient which is new of the first parameter is:{}'.format(update_R_optimizee[0]))
                
                    check = 0
                    for p in optimizee.parameters():
                        check = check + 1 if type(p.grad) == type(None) else check
                    if check > 0:
                        # initialize the grad fields properly
                        # output = f(inputs,M)
                        # output=output.permute(0,2,1)
                        # output=torch.reshape(output, (output.shape[0]*output.shape[1],output.shape[2]) )

                        # back_loss = criterion(output, labels)
                        back_loss = optimizee_loss(optimizee)
                        back_loss.backward()  # this would initialize required variables
                    
                    for i, p in enumerate(optimizee.parameters()):
                        p.grad = -update_R_optimizee[i]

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
                        lr, update, state = optimizee(g, state)
                        print('count:{}, lr_before:{}'.format(count, torch.sum(lr)/batchsize_para))

                        lr=lr/(1/opt.hand_optimizer_lr)
                        print('count:{}, lr_after:{}'.format(count, torch.sum(lr)/batchsize_para))
                        update = update+g
                                    
                        
        
                        s=torch.sum(state[0])+torch.sum(state[1])+torch.sum(state[2])+torch.sum(state[3])
                        if s > 100000:
                            break_flag=True
                            flag=True
                            break
                        

                        M.grad.data.zero_()

                        PU=torch.matmul(M.permute(0,2,1),update)
                        PU=(PU+PU.permute(0,2,1))/2
                        PPU=torch.matmul(M,PU)
                        update_R=update-PPU
                        update_R = -update_R*lr

                        M = retraction(M,update_R,1)
                        M.detach()
                        M.requires_grad=True

                localtime = time.asctime( time.localtime(time.time()) )

                
                count=count+1

 
            if break_flag==True:
                break 

        if optimizer_iteration % opt.observe_reset==0 and optimizer_iteration != 0:
            print('Reset the weight of optimizer')
            print('optimizer_iteration:{}'.format(optimizer_iteration))
            M, state = Observe_function(opt, hand_optimizee, train_loader)
            # M.requires_grad=True
        

        if flag==False:
            
            
            check_point=check_point2
            check_point2=check_point3
            check_point3=optimizee.state_dict()         
        else:
            print('=====>eigenvalue break, reloading check_point')
            optimizee.load_state_dict(check_point)


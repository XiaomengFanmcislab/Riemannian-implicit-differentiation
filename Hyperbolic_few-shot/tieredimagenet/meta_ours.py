import  torch
from    torch import nn
from    torch import optim
from    torch.nn import functional as F
from    torch.utils.data import TensorDataset, DataLoader
import  numpy as np

from    learner import Learner
from    copy import deepcopy
from torch.autograd import Variable
from hyptorch.pmath import dist_matrix, expmap0, logmap0, RiemannianBatchNorm, expmap, logmap, transp

max_norm=5
EPS = {torch.float32: 1e-6, torch.float64: 1e-8}


class Meta(nn.Module):
    """
    Meta Learner
    """
    def __init__(self, args, config):
        """

        :param args:
        """
        super(Meta, self).__init__()

        self.args=args
        self.update_lr = args.update_lr
        self.meta_lr = args.meta_lr
        self.n_way = args.n_way
        self.k_spt = args.k_spt
        self.k_qry = args.k_qry
        self.task_num = args.task_num
        self.update_step = args.update_step
        self.update_step_test = args.update_step_test


        self.net = Learner(self.args, config)


        #'''
        # optimize the meta-parameter by auto-diff, while update the parameter of meta-optimizer by implicit-diff
        to_optim          = [
                             {'params':self.net.classifier_parameters(),'lr':args.meta_lr}, 
                             # {'params':self.net.LSTM_Optimizee.parameters(),'lr':args.meta_lr*args.meta_lr_optim},  
                             #{'params':self.net.slf_attn.parameters(),'lr':args.meta_lr},
                             #{'params':self.net.controller.parameters(),'lr':args.meta_lr},   
                             #{'params':self.net.regularizer.parameters(),'lr':args.meta_lr*0.01},
                             #{'params':self.net.optimizer_direction.parameters(),'lr':args.meta_lr*0.01},                                                       
                             ]
        #'''
        to_optim_optimizer = [{'params': self.net.LSTM_Optimizee.parameters(), 'lr':args.meta_lr*args.meta_lr_optim},]
        '''
        to_optim          = [
                             {'params':self.net.specific_parameters(),'lr':args.backbone_lr}, 
                             {'params':self.net.classifier_parameters(),'lr':args.meta_lr}, 
                             {'params':self.net.specific_ks(),'lr':args.k_lr},  
                             {'params':self.net.shared_lrs(),'lr':args.meta_lr},
                             {'params':self.net.shared_klrs(),'lr':args.meta_lr},
                             {'params':self.net.shared_classifier_lrs(),'lr':args.meta_lr},
                             {'params':self.net.slf_attn.parameters(),'lr':args.meta_lr},
                             {'params':self.net.controller.parameters(),'lr':args.meta_lr},  
                             {'params':self.net.regularizer.parameters(),'lr':args.meta_lr*args.backbone_lr},
                             {'params':self.net.optimizer_direction.parameters(),'lr':args.meta_lr},                                                         
                             ]
        '''


        self.meta_optim = optim.Adam(to_optim, amsgrad=False)
        self.meta_optim_optimizer = optim.Adam(to_optim_optimizer, amsgrad=False)


        #self.meta_optim = optim.Adam(self.net.trainable_parameters(), lr=args.meta_lr, amsgrad=False,weight_decay=5e-4)

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=self.meta_optim, T_max=self.args.epoch,
                                                              eta_min=self.args.min_meta_lr)

        self.scheduler_optimizer = optim.lr_scheduler.CosineAnnealingLR(optimizer = self.meta_optim_optimizer, T_max=self.args.epoch, eta_min=self.args.min_meta_lr)


    def lambda_x( self, x, k, keepdim=False):
        #return 2 / (1 + k * x.pow(2).sum(dim=-1, keepdim=keepdim)).clamp_min(min=EPS[x.dtype])
        #return 2 / (1 + k * x.pow(2).sum(dim=-1, keepdim=keepdim))
        #print('--------------------------------')
        #print('x.norm(dim=-1, p=2, keepdim=keepdim)',x.norm(dim=-1, p=2, keepdim=keepdim))
        #print('k', k)
        #print('(1 + k * (x.norm(dim=-1, p=2, keepdim=keepdim)).pow(2))',(1 + k * (x.norm(dim=-1, p=2, keepdim=keepdim)).pow(2)))
        #print('x.norm', x.norm(dim=-1, p=2, keepdim=keepdim))
        denominator=(1 + k * (x.norm(dim=-1, p=2, keepdim=keepdim)).pow(2))
        repalce=(torch.ones(denominator.shape).cuda())*EPS[x.dtype]
        denominator=torch.where(denominator==0,repalce,denominator)
        #print('denominator', denominator)

        return 2 / denominator

    def orthogonality(self,x,Eu_grad):

        lambda_x=self.lambda_x(x,self.args.curvature,True)
        #print ('lambda_x', lambda_x)
        return (1/(lambda_x*lambda_x))*Eu_grad


    def parallel_transport(self, x_t_1, x_t, old_g, k):

        return transp(x_t_1, x_t, old_g, k)



    def clip_grad_by_norm_(self, grad, max_norm):
        """
        in-place gradient clipping.
        :param grad: list of gradients
        :param max_norm: maximum norm allowable
        :return:
        """

        total_norm = 0
        counter = 0
        for g in grad:
            param_norm = g.data.norm(2)
            total_norm += param_norm.item() ** 2
            counter += 1
        total_norm = total_norm ** (1. / 2)
        #print('total norm',total_norm)

        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            for g in grad:
                g.data.mul_(clip_coef)

        return total_norm/counter

    def loss_function(self, x_input, y_input, classifier_weights, classifier_fast_weights):
        loss_q = F.cross_entropy(x_input, y_input)

        loss_distance = 0

        for i in range(self.args.n_way):
            loss_distance = loss_distance + self.args.i_lambda/2*dist_matrix(classifier_weights[i].unsqueeze(0), classifier_fast_weights[i].unsqueeze(0), k=self.args.curvature)

        return loss_q+loss_distance



    def loss_function2(self, x_input, y_input, classifier_weights, classifier_fast_weights):
        loss_q = F.cross_entropy(x_input, y_input)

        loss_distance = 0

        for i in range(self.args.n_way):
            loss_distance = loss_distance + self.args.i_lambda/2*torch.matmul(classifier_weights[i], classifier_fast_weights[i])

        return loss_q+loss_distance




    def forward(self, x_spt, y_spt, x_qry, y_qry,epoch):
        """

        :param x_spt:   [b, setsz, c_, h, w]
        :param y_spt:   [b, setsz]
        :param x_qry:   [b, querysz, c_, h, w]
        :param y_qry:   [b, querysz]
        :return:
        """
        querysz = x_qry.size(1)

        losses_q = [0 for _ in range(self.update_step + 1)]  # losses_q[i] is the loss on step i
        corrects = [0 for _ in range(self.update_step + 1)]

        losses_q_numpy = [0 for _ in range(self.update_step + 1)] 

        loss_meta=0

        classifier_parameter_end = []
        state=None
        classifier_weights = self.net.classifier.clone()
        for i in range(self.args.task_num):

            per_step_loss_importance_vectors = self.get_per_step_loss_importance_vector(epoch)

            #specific_parameters_fast_weights, classifier_fast_weights, specific_k_fast_weights = self.net.finetune_classifier(x_spt[i], y_spt[i], specific_vars=None, specific_kvars=None, shared_vars=None, bn_training=True)

            # 1. run the i-th task and compute loss for k=0
            logits = self.net(x_spt[i], classifier_vars=None, flag=1)
            loss = F.cross_entropy(logits, y_spt[i])



            classifier_grad = torch.autograd.grad(loss, self.net.classifier, allow_unused= True)
            #g=classifier_grad[0].detach()
            g=classifier_grad[0].detach()

            # lr, update, state = self.net.LSTM_Optimizee(g, state)
            update=self.args.update_lr*g
            # update=update*self.args.updatedivide
            # update=update+g
            # lr=lr*self.args.lrdivide

            #self.net.classifier.zero_()

            ## orthogonality projection and  retraction

            Riemannian_grad=self.orthogonality(self.net.classifier, update)
            old_classifier_fast_weights=self.net.classifier.clone()
            # lr=lr.squeeze()

            classifier_fast_weights_set=[]
            for j in range(self.args.n_way):
                classifier_fast_weights_set.append(expmap(self.net.classifier[j,:].unsqueeze(0), -1*Riemannian_grad[j,:].unsqueeze(0), k=self.args.curvature))
            classifier_fast_weights=torch.cat(classifier_fast_weights_set, dim=0)
            classifier_fast_weights=classifier_fast_weights.squeeze()

            
           
            # this is the loss and accuracy before first update
            with torch.no_grad():
                # [setsz, nway]
                logits_q = self.net(x_qry[i], classifier_vars=None, flag=1)
                loss_q = F.cross_entropy(logits_q, y_qry[i])

                losses_q[0] += loss_q
                #loss_meta=loss_meta+loss_q

                pred_q = F.softmax(logits_q, dim=1).argmax(dim=1)
                correct = torch.eq(pred_q, y_qry[i]).sum().item()
                corrects[0] = corrects[0] + correct


            # this is the loss and accuracy after the first update
            with torch.no_grad():
                # [setsz, nway]
                logits_q = self.net(x_qry[i], classifier_vars=classifier_fast_weights, flag=2)
                loss_q = F.cross_entropy(logits_q, y_qry[i])
                losses_q[1] += loss_q
                loss_meta=loss_meta+per_step_loss_importance_vectors[0]*loss_q
                # [setsz]
                pred_q = F.softmax(logits_q, dim=1).argmax(dim=1)
                correct = torch.eq(pred_q, y_qry[i]).sum().item()
                corrects[1] = corrects[1] + correct


            

            
            for k in range(1, self.update_step):
                classifier_fast_weights = Variable(classifier_fast_weights)

                classifier_fast_weights.requires_grad = True
                #print('k',k)
                # 1. run the i-th task and compute loss for k=1~K-1
                logits = self.net(x_spt[i], classifier_vars=classifier_fast_weights, flag=2)
                # loss_q = F.cross_entropy(logits, y_spt[i])
                # print('loss_q', loss_q)
                # loss_distance = 0

                # for i in range(self.args.n_way):
                #     loss_distance = loss_distance + self.args.i_lambda/2*dist_matrix(classifier_weights[i].unsqueeze(0), classifier_fast_weights[i].unsqueeze(0), k=self.args.curvature)
                
                # loss = loss_q+loss_distance.squeeze()
                # print('loss', loss)
                loss = F.cross_entropy(logits, y_spt[i])
                # loss = self.loss_function(logits, y_spt[i], classifier_weights, classifier_fast_weights)
                # 2. compute grad on theta_pi
                # print('loss', loss)
                # print('classifier_weights', classifier_weights)

                classifier_grad = torch.autograd.grad(loss, classifier_fast_weights)
                #g=classifier_grad[0].detach()
                g=classifier_grad[0]
                with torch.no_grad():
                # lr, update, state = self.net.LSTM_Optimizee(g, state)
                # update=update.squeeze()
                # update=update*self.args.updatedivide
                # update=update+g
                # lr=lr*self.args.lrdivide

                    lr, update, state = self.net.LSTM_Optimizee(g, state)
                    update=update.squeeze()
                    update=update*self.args.updatedivide
                    update=update+g
                    lr=lr*self.args.lrdivide



                    Riemannian_grad=self.orthogonality(classifier_fast_weights, g)
                    update=-1*self.args.update_lr*Riemannian_grad 

                    lr=lr.squeeze()

                    #classifier_fast_weights.zero_()
                    
                    # lr=lr.squeeze()
                    # for j in range(self.args.n_way):
                    #     classifier_fast_weights[j,:] = expmap(classifier_fast_weights[j,:].unsqueeze(0), Riemannian_grad[j,:].unsqueeze(0), k=self.args.curvature)

                    #classifier_fast_weights= expmap(classifier_fast_weights, Riemannian_grad, k=self.args.curvature)

                    

                    classifier_fast_weights_set=[]
                    for j in range(self.args.n_way):
                        classifier_fast_weights_set.append(expmap(classifier_fast_weights[j,:].unsqueeze(0), -1*lr[j]*Riemannian_grad[j,:].unsqueeze(0), k=self.args.curvature))
                    classifier_fast_weights=torch.cat(classifier_fast_weights_set, dim=0)
                    classifier_fast_weights=classifier_fast_weights.squeeze()


                    #print('classifier_fast_weights', classifier_fast_weights.shape)

                    logits_q = self.net(x_qry[i],  classifier_vars=classifier_fast_weights, flag=2)
                    # loss_q will be overwritten and just keep the loss_q on last update step.
                    #print('k',k)
                    loss_q = F.cross_entropy(logits_q, y_qry[i])
                    losses_q[k + 1] += loss_q
                    loss_meta=loss_meta+per_step_loss_importance_vectors[k]*loss_q

                    
                    pred_q = F.softmax(logits_q, dim=1).argmax(dim=1)
                    correct = torch.eq(pred_q, y_qry[i]).sum().item()  # convert to numpy
                    corrects[k + 1] = corrects[k + 1] + correct

                    accs = np.array(corrects) / (querysz * self.args.task_num)

            classifier_parameter_end.append(classifier_fast_weights)


        # end of all tasks
        # sum over all losses on query set across all tasks
        loss_q = losses_q[-1] / self.args.task_num
        #loss_meta = loss_meta/(task_num*(self.update_step+1))

        for i in range(self.update_step + 1):
            losses_q_numpy[i]=losses_q[i].cpu().detach().numpy().tolist()
        print('training loss',losses_q_numpy)
        print('loss_meta',loss_meta)

        # optimize theta parameters
        
       

        optimizer_grad = torch.zeros_like(self.net.classifier)
        # loss_end = 0
        
        
        # params_before_0 = params_before[0].clone()
        classifier_weights = Variable(classifier_weights)
        classifier_weights.requires_grad = True
        for i in range(self.args.task_num):
            classifier_fast_weights_end = classifier_parameter_end[i].clone().detach()
            classifier_fast_weights_end.requires_grad = True
            logits = self.net(x_qry[i], classifier_vars = classifier_fast_weights_end, flag = 2)
            # loss_end = F.cross_entropy(logits, y_qry[i])
            loss_end = self.loss_function(logits, y_qry[i], classifier_weights, classifier_fast_weights_end)
            g_temp = torch.autograd.grad(loss_end, classifier_fast_weights_end, retain_graph = True, create_graph = True)[0]

            # update_gradient = torch.autograd.grad(g_temp, classifier_weights, grad_outputs = torch.ones_like(update), retain_graph = True)[0]
            # print('update_gradient', update_gradient)

            # orthogonal projection
            Riemannian_grad=self.orthogonality(classifier_fast_weights_end, g_temp)
            

            update=-1*self.args.update_lr*Riemannian_grad

       
            # print('Riemannian_grad_shape', Riemannian_grad.shape) [5, 640]

            classifier_fast_weights_end_update_set = []
            for j in range(self.args.n_way):
                classifier_fast_weights_end_update_set.append(expmap(classifier_fast_weights_end[j,:].unsqueeze(0), update[j,:].unsqueeze(0), k=self.args.curvature))
                # print('Riemannian_grad_j_unsqueeze', Riemannian_grad[j,:].unsqueeze(0).shape) [1, 640]
            classifier_fast_weights_end_update = torch.cat(classifier_fast_weights_end_update_set, dim=0)
            classifier_fast_weights_end_update = classifier_fast_weights_end_update.squeeze()

            vector = g_temp.detach().clone()
            Jacobi_vector = vector

            for n_s in range(self.args.Neumann_series):
                vector_temp = torch.autograd.grad(classifier_fast_weights_end_update, update, grad_outputs = vector, retain_graph = True)[0]

                vector_temp = torch.autograd.grad(update, classifier_fast_weights_end, grad_outputs = vector_temp, retain_graph  = True )[0]
                

                vector_temp2 = torch.autograd.grad(classifier_fast_weights_end_update, classifier_fast_weights_end, grad_outputs = vector, retain_graph = True)[0]

                vector = self.args.Neumann_alpha*(vector_temp + vector_temp2)
                Jacobi_vector = Jacobi_vector + vector

            Jacobi_vector_sum = torch.sum(Jacobi_vector).detach().cpu().numpy().tolist()

            # if np.isnan(Jacobi_vector_sum):
            #     vector_temp_len = 
            if np.isnan(Jacobi_vector_sum):
                print('------------------------------------------------')
                print('error')
                optimize_flag = False
                break

            vector_M_update = torch.autograd.grad(classifier_fast_weights_end_update, update, grad_outputs = Jacobi_vector, retain_graph  =True)

            update_R_optimizee = torch.autograd.grad(update, classifier_weights, grad_outputs = vector_M_update, retain_graph = True)

            # 需要检查求得的梯度是否存在nan，如果存在则放弃本次更新,。
            # 如果梯度出现nan，那么就放弃这个任务的梯度，并不是放弃所有的更新
            optimize_flag = True
            for i in range(len(update_R_optimizee)):
                update_R_optimizee_check = torch.sum(update_R_optimizee[i]).detach().cpu().numpy().tolist()

                if np.isnan(update_R_optimizee_check):
                    optimize_flag = False
                    # print('********************************')
                    # print(update_R_optimizee[i])
                    break
                    
            # print('optimize_flag', optimize_flag )
            if optimize_flag == False:
                print('There has nan in gradient')
                continue

            
            optimizer_grad = optimizer_grad + update_R_optimizee[0]


        check = 0
        if type(self.net.classifier.grad) == type(None):
            check = check + 1

        if check>0:
            back_loss = self.optimize_loss(self.net.classifier)

            back_loss.backward()


        
        self.net.classifier.grad = optimizer_grad

        network_weight_grad_copy = optimizer_grad.clone()
        grad_mean = torch.sum(torch.norm(network_weight_grad_copy,p=1,dim=(0))).detach().cpu().numpy().tolist()
        print('grad_mean:{}'.format( grad_mean))

        self.meta_optim.step()
     

        contrast = self.net.classifier - classifier_weights

        loss_con = torch.sum(torch.norm(contrast,p=1,dim=(0))).detach().cpu().numpy().tolist()
        print('loss_con1', loss_con)

        self.scheduler.step(epoch)


        optimizer_grad = []

        print('--------------------------meta-optimization-start-----------------------')

        params_before = list(self.net.LSTM_Optimizee.parameters())
        params_before_0 = params_before[0].clone()
        for i in range (len(params_before)):
            optimizer_grad.append(torch.zeros_like(params_before[i]))
        for i in range(self.args.task_num):
            classifier_fast_weights_end = classifier_parameter_end[i].clone().detach()
            classifier_fast_weights_end.requires_grad = True
            logits = self.net(x_qry[i], classifier_vars = classifier_fast_weights_end, flag = 2)
            loss_end = F.cross_entropy(logits, y_qry[i])
            g_temp = torch.autograd.grad(loss_end, classifier_fast_weights_end, retain_graph = True)[0]

            g_temp = Variable(g_temp)

            g_temp.requires_grad = True
            lr, update, state = self.net.LSTM_Optimizee(g_temp, state)

            update=update.squeeze()
            update=update*self.args.updatedivide
            update=update+g
            lr=lr*self.args.lrdivide

            # orthogonal projection
            Riemannian_grad=self.orthogonality(classifier_fast_weights_end, update)
            lr=lr.squeeze()
            # print('Riemannian_grad_shape', Riemannian_grad.shape) [5, 640]

            for j in range(self.args.n_way):
                Riemannian_grad[j,:] = -1*Riemannian_grad[j,:]*lr[j]



            classifier_fast_weights_end_update_set = []
            for j in range(self.args.n_way):
                classifier_fast_weights_end_update_set.append(expmap(classifier_fast_weights_end[j,:].unsqueeze(0), Riemannian_grad[j,:].unsqueeze(0), k=self.args.curvature))
                # print('Riemannian_grad_j_unsqueeze', Riemannian_grad[j,:].unsqueeze(0).shape) [1, 640]
            classifier_fast_weights_end_update = torch.cat(classifier_fast_weights_end_update_set, dim=0)
            classifier_fast_weights_end_update = classifier_fast_weights_end_update.squeeze()

            vector = g_temp.detach().clone()
            Jacobi_vector = vector

            for n_s in range(self.args.Neumann_series):
                vector_temp = torch.autograd.grad(classifier_fast_weights_end_update, classifier_fast_weights_end, grad_outputs = vector, retain_graph = True)[0]

                vector_temp = torch.autograd.grad(Riemannian_grad, g_temp, grad_outputs = vector_temp, retain_graph  = True )[0]
                vector_temp = self.Hessian_vector_product(classifier_fast_weights_end, vector_temp, x_qry[i], y_qry[i])

                vector_temp2 = torch.autograd.grad(classifier_fast_weights_end_update, classifier_fast_weights_end, grad_outputs = vector, retain_graph = True)[0]

                vector = vector - self.args.Neumann_alpha*(vector_temp + vector_temp2)
                Jacobi_vector = Jacobi_vector + vector

            Jacobi_vector_sum = torch.sum(Jacobi_vector).detach().cpu().numpy().tolist()

            # if np.isnan(Jacobi_vector_sum):
            #     vector_temp_len = 
            if np.isnan(Jacobi_vector_sum):
                print('------------------------------------------------')
                print('error')
                optimize_flag = False
                break

            vector_M_update = torch.autograd.grad(classifier_fast_weights_end_update, Riemannian_grad, grad_outputs = Jacobi_vector, retain_graph  =True)

            update_R_optimizee = torch.autograd.grad(Riemannian_grad, self.net.LSTM_Optimizee.parameters(), grad_outputs = vector_M_update, retain_graph = True)

            # 需要检查求得的梯度是否存在nan，如果存在则放弃本次更新,。
            # 如果梯度出现nan，那么就放弃这个任务的梯度，并不是放弃所有的更新
            optimize_flag = True
            for i in range(len(update_R_optimizee)):
                update_R_optimizee_check = torch.sum(update_R_optimizee[i]).detach().cpu().numpy().tolist()

                if np.isnan(update_R_optimizee_check):
                    optimize_flag = False
                    # print('********************************')
                    # print(update_R_optimizee[i])
                    break
                    
            # print('optimize_flag', optimize_flag )
            if optimize_flag == False:
                print('There has nan in gradient')
                continue

            for i in range(len(update_R_optimizee)):
                optimizer_grad[i] = optimizer_grad[i] + update_R_optimizee[i]


            
        check = 0
        for p in self.net.LSTM_Optimizee.parameters():
            check = check+1 if type(p.grad) == type(None) else check

        if check>0:
            back_loss = self.optimize_loss2(self.net.LSTM_Optimizee)

            back_loss.backward()


        for i,p in enumerate(self.net.LSTM_Optimizee.parameters()):
            p.grad = optimizer_grad[i]

        network_weight_grad_copy = optimizer_grad[0]
        grad_mean = torch.sum(torch.norm(network_weight_grad_copy,p=1,dim=(0))).detach().cpu().numpy().tolist()
        print('grad_mean:{}'.format( grad_mean))

        self.meta_optim_optimizer.step()

        params_after = list( self.net.LSTM_Optimizee.parameters())

        contrast = params_after[0] - params_before_0

        loss_con = torch.sum(torch.norm(contrast,p=1,dim=(0))).detach().cpu().numpy().tolist()
        print('loss_con2', loss_con)



        #torch.nn.utils.clip_grad_value_(self.net.specific_parameters(),5)

        # print('meta update')
        # for p in self.net.parameters()[:5]:
        #   print(torch.norm(p).item())
        

        self.scheduler_optimizer.step(epoch)

        print('--------------------------meta-optimization-end-----------------------')


       

        return accs


    def Hessian_vector_product(self, classifier_fast_weights, vector, x_qry, y_qry):
        logits = self.net(x_qry, classifier_vars = classifier_fast_weights, flag = 2)
        loss_end = F.cross_entropy(logits, y_qry)

        grad_M = torch.autograd.grad(loss_end, classifier_fast_weights, create_graph = True, retain_graph  =True)[0]
        vec = vector.cuda()

        h = torch.sum(grad_M * vec)
        hvp = torch.autograd.grad(h, classifier_fast_weights)[0]

        return hvp

    def optimize_loss(self, optimizer):
        optimizer_param_sum = 0

        optimizer_param_sum = torch.sum(optimizer)

        return optimizer_param_sum

    def optimize_loss2(self, optimizer):
        optimizer_param_sum = 0

        for param in optimizer.parameters():
            optimizer_param_sum = optimizer_param_sum + torch.sum(param)

        return optimizer_param_sum


    def get_per_step_loss_importance_vector(self,current_epoch):
        """
        Generates a tensor of dimensionality (num_inner_loop_steps) indicating the importance of each step's target
        loss towards the optimization loss.
        :return: A tensor to be used to compute the weighted average of the loss, useful for
        the MSL (Multi Step Loss) mechanism.
        """
        loss_weights = np.ones(shape=(self.args.update_step)) * (
                1.0 / self.args.update_step)
        decay_rate = 1.0 / self.args.update_step / self.args.multi_step_loss_num_epochs
        min_value_for_non_final_losses = 0.03 / self.args.update_step
        for i in range(len(loss_weights) - 1):
            curr_value = np.maximum(loss_weights[i] - (current_epoch * decay_rate), min_value_for_non_final_losses)
            loss_weights[i] = curr_value

        curr_value = np.minimum(
            loss_weights[-1] + (current_epoch * (self.args.update_step - 1) * decay_rate),
            1.0 - ((self.args.update_step - 1) * min_value_for_non_final_losses))
        loss_weights[-1] = curr_value
        loss_weights = torch.Tensor(loss_weights).cuda()
        return loss_weights


    def finetunning(self, x_spt, y_spt, x_qry, y_qry):
        """

        :param x_spt:   [setsz, c_, h, w]
        :param y_spt:   [setsz]
        :param x_qry:   [querysz, c_, h, w]
        :param y_qry:   [querysz]
        :return:
        """

        querysz = x_qry.size(0)

        corrects = [0 for _ in range(self.update_step_test + 1)]
        losses_q_numpy = [0 for _ in range(self.update_step_test + 1)] 

        # in order to not ruin the state of running_mean/variance and bn_weight/bias
        # we finetunning on the copied model instead of self.net
        net = deepcopy(self.net)


        #specific_parameters_fast_weights, classifier_fast_weights, specific_k_fast_weights = net.finetune_classifier(x_spt, y_spt,specific_vars=None, specific_kvars=None, shared_vars=None, bn_training=True)

        # 1. run the i-th task and compute loss for k=0

        logits = net(x_spt, classifier_vars=None, flag=1)
        loss = F.cross_entropy(logits, y_spt)

        state=None
        classifier_grad = torch.autograd.grad(loss, net.classifier, allow_unused= True)
        g=classifier_grad[0].detach()

        update=g
        lr=self.args.update_lr
        

        #net.classifier.zero_()

        ## orthogonality projection and  retraction

        Riemannian_grad=self.orthogonality(net.classifier,update)

        classifier_fast_weights_set=[]
        for j in range(self.args.n_way):
            classifier_fast_weights_set.append(expmap(net.classifier[j,:].unsqueeze(0), -1*lr*Riemannian_grad[j,:].unsqueeze(0), k=self.args.curvature))
        classifier_fast_weights=torch.cat(classifier_fast_weights_set,dim=0)
        classifier_fast_weights=classifier_fast_weights.squeeze()

        # this is the loss and accuracy before first update
        with torch.no_grad():
            # [setsz, nway]
            logits_q = net(x_qry,  classifier_vars=None, flag=1)
            loss_q = F.cross_entropy(logits_q, y_qry)
            losses_q_numpy[0]=losses_q_numpy[0]+loss_q.detach()
            # [setsz]
            pred_q = F.softmax(logits_q, dim=1).argmax(dim=1)
            # scalar
            correct = torch.eq(pred_q, y_qry).sum().item()
            corrects[0] = corrects[0] + correct


        # this is the loss and accuracy after the first update
        with torch.no_grad():
            # [setsz, nway]
            logits_q = net(x_qry,  classifier_vars=classifier_fast_weights, flag=2)
            loss_q = F.cross_entropy(logits_q, y_qry)
            losses_q_numpy[1]=losses_q_numpy[1]+loss_q.detach()            
            # [setsz]
            pred_q = F.softmax(logits_q, dim=1).argmax(dim=1)
            # scalar
            correct = torch.eq(pred_q, y_qry).sum().item()
            corrects[1] = corrects[1] + correct

        for k in range(1, self.update_step_test):
            # 1. run the i-th task and compute loss for k=1~K-1
            logits = net(x_spt, classifier_vars=classifier_fast_weights, flag=2)
            loss = F.cross_entropy(logits, y_spt)
            # 2. compute grad on theta_pi

            classifier_grad = torch.autograd.grad(loss, classifier_fast_weights, retain_graph=True, allow_unused= True)
            g=classifier_grad[0].detach()

            update=g
            lr=self.args.update_lr
            

            #classifier_fast_weights.zero_()
            Riemannian_grad=self.orthogonality(classifier_fast_weights, update)

            # for j in range(self.args.n_way):
            #     classifier_fast_weights[j,:] = expmap(classifier_fast_weights[j,:].unsqueeze(0), Riemannian_grad[j,:].unsqueeze(0), k=self.args.curvature)

            #classifier_fast_weights= expmap(classifier_fast_weights, Riemannian_grad, k=self.args.curvature)

            classifier_fast_weights_set=[]
            for j in range(self.args.n_way):
                classifier_fast_weights_set.append(expmap(classifier_fast_weights[j,:].unsqueeze(0), -1*lr*Riemannian_grad[j,:].unsqueeze(0), k=self.args.curvature))
            classifier_fast_weights=torch.cat(classifier_fast_weights_set, dim=0)
            classifier_fast_weights=classifier_fast_weights.squeeze()            

            logits_q = net(x_qry, classifier_vars=classifier_fast_weights, flag=2)
            # loss_q will be overwritten and just keep the loss_q on last update step.
            loss_q = F.cross_entropy(logits_q, y_qry)
            losses_q_numpy[k+1]=losses_q_numpy[k+1]+loss_q.detach()
            with torch.no_grad():
                pred_q = F.softmax(logits_q, dim=1).argmax(dim=1)
                correct = torch.eq(pred_q, y_qry).sum().item()  # convert to numpy
                corrects[k + 1] = corrects[k + 1] + correct

        for i in range(self.update_step_test + 1):
            losses_q_numpy[i]=losses_q_numpy[i].cpu().detach().numpy().tolist()
        print('test loss',losses_q_numpy)

        del net

        accs = np.array(corrects) / querysz

        return accs



def main():
    pass


if __name__ == '__main__':
    main()

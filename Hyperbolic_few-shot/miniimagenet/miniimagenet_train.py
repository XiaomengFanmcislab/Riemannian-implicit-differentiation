import  torch, os
import  numpy as np
import  scipy.stats
from    torch.utils.data import DataLoader
from    torch.optim import lr_scheduler
import  random, sys, pickle
import  argparse

from meta_rsgd import Meta


def mean_confidence_interval(accs, confidence=0.95):
    n = accs.shape[0]
    m, se = np.mean(accs), scipy.stats.sem(accs)
    h = se * scipy.stats.t._ppf((1 + confidence) / 2, n - 1)
    return m, h


def main():

    torch.manual_seed(222)
    torch.cuda.manual_seed_all(222)
    np.random.seed(222)

    print(args)

    config = [
        #(input_channel, output_channel, component_num, specific_num, Riemannian_component_num, max_pool_padding, No.layer )
        ('block', [3, 64, 16, 16, 16, 0, '1']),
        ('block', [64, 160, 16, 16, 16, 0, '2']),
        ('block', [160, 320, 16, 16, 16, 0, '3']),
        ('block', [320, 640, 16, 16, 16, 0, '4']),
        #('distance',w,h,compoent_num,all_channel,class_num, Riemannian_component_num)
        ('distance', [5, 5, 16, 640, 5, 16])
    ]

    print('config',config)

    device = torch.device('cuda')
    maml = Meta(args, config).to(device)

    tmp = filter(lambda x: x.requires_grad, maml.parameters())
    num = sum(map(lambda x: np.prod(x.shape), tmp))
    print(maml)
    print('Total trainable tensors:', num)


    from dataloader.mini_imagenet import MiniImageNet as Dataset
    from dataloader.samplers import CategoriesSampler

    # batchsz here means total episode number
    trainset = Dataset('train', args)
    train_sampler = CategoriesSampler(trainset.label, 100, args.n_way, (args.k_spt + args.k_qry)*args.task_num)
    train_loader = DataLoader(dataset=trainset, batch_sampler=train_sampler, num_workers=8, pin_memory=True)

    valset = Dataset('val', args)
    val_sampler = CategoriesSampler(valset.label, 500, args.n_way, args.k_spt + args.k_qry)
    val_loader = DataLoader(dataset=valset, batch_sampler=val_sampler, num_workers=8, pin_memory=True)

    test_set = Dataset('test', args)
    test_sampler = CategoriesSampler(test_set.label, 600, args.n_way, args.k_spt + args.k_qry)
    test_loader = DataLoader(test_set, batch_sampler=test_sampler, num_workers=8, pin_memory=True)



    count=0
    for epoch in range(args.epoch):
        # fetch meta_batchsz num of episode each time

        for i, batch in enumerate(train_loader, 1):

            task_spt_data=[]
            task_spt_label=[]

            task_qry_data=[]
            task_qry_label=[]

            data, _ = [_.cuda() for _ in batch]

            data=data.squeeze()

            p = args.k_spt * args.n_way * args.task_num
            data_spt, data_qry = data[:p], data[p:]

            spt_label = torch.arange(args.n_way).repeat(args.k_spt)
            spt_label = spt_label.type(torch.cuda.LongTensor)

            qry_label = torch.arange(args.n_way).repeat(args.k_qry)
            qry_label = qry_label.type(torch.cuda.LongTensor)  

            for t in  range(args.task_num):   

                spt_index=[i for i in range(args.k_spt * args.n_way)]
                random.shuffle(spt_index)

                qry_index=[i for i in range(args.k_qry * args.n_way)]
                random.shuffle(qry_index)

                t_data_spt=data_spt[args.k_spt*args.n_way*t:args.k_spt*args.n_way*(t+1),:]
                t_data_qry=data_qry[args.k_qry*args.n_way*t:args.k_qry*args.n_way*(t+1),:]

                t_data_spt=t_data_spt[spt_index,:]
                t_data_qry=t_data_qry[qry_index,:]

                t_spt_label=spt_label[spt_index]
                t_qry_label=qry_label[qry_index]

                task_spt_data.append(t_data_spt.unsqueeze(0).detach())
                task_spt_label.append(t_spt_label.unsqueeze(0).detach())
                task_qry_data.append(t_data_qry.unsqueeze(0).detach())
                task_qry_label.append(t_qry_label.unsqueeze(0).detach())

            task_spt_data=torch.cat(task_spt_data,dim=0)
            task_spt_label=torch.cat(task_spt_label,dim=0)
            task_qry_data=torch.cat(task_qry_data,dim=0)
            task_qry_label=torch.cat(task_qry_label,dim=0)

            del data
            del data_spt
            del data_qry
            del t_data_spt
            del t_data_qry
            del spt_label
            del qry_label
            del t_spt_label
            del t_qry_label

            # print('task_spt_data',task_spt_data.shape)
            # print('task_spt_label',task_spt_label.shape)
            # print('task_qry_data',task_qry_data.shape)
            # print('task_qry_label',task_qry_label.shape)

            accs = maml(task_spt_data, task_spt_label, task_qry_data, task_qry_label, epoch)
            count=count+1

            print('epoch:', epoch, 'training acc:', accs)
        if epoch%10==0:
	        accs_all_test = []

	        for i, batch in enumerate(test_loader, 1):
	            if torch.cuda.is_available():
	                data, _ = [_.cuda() for _ in batch]
	            else:
	                data = batch[0]

	            data=data.squeeze()
	            
	            p = args.k_spt * args.n_way
	            data_shot, data_query = data[:p], data[p:]

	            spt_label = torch.arange(args.n_way).repeat(args.k_spt)
	            spt_label = spt_label.type(torch.cuda.LongTensor)

	            qry_label = torch.arange(args.n_way).repeat(args.k_qry)
	            qry_label = qry_label.type(torch.cuda.LongTensor)  

	            accs = maml.finetunning(data_shot, spt_label, data_query, qry_label)
	            accs_all_test.append(accs)

	        # [b, update_step+1]
	        accs = np.array(accs_all_test).mean(axis=0).astype(np.float16)*100
	        print('epoch:', epoch, ', Test acc:', accs)


if __name__ == '__main__':

    argparser = argparse.ArgumentParser()
    argparser.add_argument('--epoch', type=int, help='epoch number', default=600)
    argparser.add_argument('--multi_step_loss_num_epochs', type=int, help='epoch number', default=600)
    argparser.add_argument('--n_way', type=int, help='n way', default=5)
    argparser.add_argument('--k_spt', type=int, help='k shot for support set', default=5)
    argparser.add_argument('--k_qry', type=int, help='k shot for query set', default=15)
    argparser.add_argument('--imgsz', type=int, help='imgsz', default=84)
    argparser.add_argument('--imgc', type=int, help='imgc', default=3)
    argparser.add_argument('--dim', type=int, help='dim', default=640)
    argparser.add_argument('--outputdim', type=int, help='outputdim', default=1)
    argparser.add_argument('--temperature', type=int, help='temperature', default=1)
    argparser.add_argument('--task_num', type=int, help='meta batch size, namely task num', default=2)
    argparser.add_argument('--meta_lr', type=float, help='meta-level outer learning rate', default=0.01)
    argparser.add_argument('--meta_lr_optim', type=float, help='meta-level outer learning rate', default=0.01)
    argparser.add_argument('--min_meta_lr', type=float, help='meta-level outer learning rate', default=1e-6)      
    argparser.add_argument('--backbone_lr', type=float, help='meta-level outer learning rate', default=1e-5)
    argparser.add_argument('--update_lr', type=float, help='task-level inner update learning rate', default=5)
    # argparser.add_argument('--update_lr2', type=float, help='task-level inner update learning rate', default=0.1)
    argparser.add_argument('--k_lr', type=float, help='task-level inner update learning rate', default=1e-5)
    argparser.add_argument('--curvature', type=float, help='curvature', default=-1)
    argparser.add_argument('--update_step', type=int, help='task-level inner update steps', default=4)
    argparser.add_argument('--update_step_test', type=int, help='update steps for finetunning', default=10)
    argparser.add_argument('--divide', type=float, help='divide for the curvature', default=1e-1)
    argparser.add_argument('--lrdivide', type=float, help='divide for the curvature', default=5)
    argparser.add_argument('--updatedivide', type=float, help='divide for the curvature', default=1)
    argparser.add_argument('--Neumann_alpha', type=float, help='Neumann_alpha', default=1e-1)
    argparser.add_argument('--Neumann_series', type=float, help='Neumann_series', default=5)
    argparser.add_argument('--i_lambda', type = float, help = 'implicit term parameters', default = 0.1)

    args = argparser.parse_args()  

    print('args',args)

    main()

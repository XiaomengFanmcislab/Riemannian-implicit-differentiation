CUDA_VISIBLE_DEVICES=1 python main_implicit3_3.py --dataset cifar100 --num_classes 100 --imb_factor 0.005 >& vali_100_200_implicit3_1.log

CUDA_VISIBLE_DEVICES=1 python main_implicit3_3.py --dataset cifar10 --num_classes 10 --imb_factor 0.005 >& vali_10_200_implicit3_1.log

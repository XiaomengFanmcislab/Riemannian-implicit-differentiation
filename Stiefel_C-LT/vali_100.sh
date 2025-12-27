CUDA_VISIBLE_DEVICES=0 python main_implicit3_3.py --dataset cifar100 --num_classes 100 --imb_factor 0.01 >& vali_100_100_implicit3.log

CUDA_VISIBLE_DEVICES=0 python main_implicit3_3.py --dataset cifar10 --num_classes 10 --imb_factor 0.01 >& vali_10_100_implicit3.log

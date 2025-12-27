CUDA_VISIBLE_DEVICES=1 python main_implicit3_3.py --dataset cifar100 --num_classes 100 --imb_factor 0.05 >& vali_100_20_implicit3_1.log

CUDA_VISIBLE_DEVICES=1 python main_implicit3_3.py --dataset cifar10 --num_classes 10 --imb_factor 0.05 >& vali_10_20_implicit3_1.log



for l in {-1,-0.5,-0.1}
#for l in {-0.05,-0.01}
do
CUDA_VISIBLE_DEVICES=0 python miniimagenet_train.py --meta_lr 5e-3 --update_lr 5 --meta_lr_optim 1e-1 --curvature ${l} --k_spt 1 >& metalr5e-3+1e-1_updatelr5_curvature${l}_multistep500_shot1.log
done



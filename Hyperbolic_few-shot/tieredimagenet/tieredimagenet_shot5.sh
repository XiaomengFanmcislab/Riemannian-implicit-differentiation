

for l in {-1,-0.5,-0.1}
#for l in {-0.05,-0.01}
do
CUDA_VISIBLE_DEVICES=1 python miniimagenet_train.py --meta_lr 1e-2 --update_lr 5 --meta_lr_optim 1e-1 --curvature ${l} >& metalr1e-2+1e-1_updatelr5_curvature${l}_multistep300_1.log
done




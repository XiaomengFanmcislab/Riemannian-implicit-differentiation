
for l in {-0.1,-1,-0.5}
#for l in {-0.05,-0.01}
do
CUDA_VISIBLE_DEVICES=0 python miniimagenet_train.py --meta_lr 1e-1 --update_lr 5 --meta_lr_optim 1e-2 --curvature ${l} >& metalr1e-1+1e-2_updatelr5_curvature${l}_multistep600_lambda0.1.log
done




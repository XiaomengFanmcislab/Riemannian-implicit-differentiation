# for l in {1,2,3}
for l in {-0.1,-0.5,-1}
do
CUDA_VISIBLE_DEVICES=0 python miniimagenet_train.py --meta_lr 1e-1 --update_lr 5 --meta_lr_optim 1e-2 --curvature ${l} --k_spt 1  --update_step 4 --update_step_test 10 >& metalr1e-1+1e-2_updatelr5_curvature${l}_multistep150_shot1_lambda0.1.log
done




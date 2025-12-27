import argparse

def parse_opt():
    parser = argparse.ArgumentParser()
    # Data input settings
    parser.add_argument('--DIM', type=int, default=5)
    parser.add_argument('--batchsize_para', type=int, default=20)
    parser.add_argument('--batchsize_data', type=int, default=512)
    parser.add_argument('--datapath', type=str, default='data')
    parser.add_argument('--prepath', type=str, default='checkpoint/50_0.1_hand_optimizer_lr1_Observe300_Epochs20000_Optimizee_Train_Steps100_train_steps5.pth')     
    parser.add_argument('--UnRoll_STEPS', type=int, default=5)
    args = parser.parse_args()
    return args
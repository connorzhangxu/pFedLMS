import argparse
import random
from FLAlgorithms.trainmodel.models import Mclr_Logistic, DNN, QuantizedDNN, CifarNet, QuantizedCifarNet, VGG
from FLAlgorithms.trainmodel.resnet import resnet18
import torch
import numpy as np
import copy
from FLAlgorithms.servers.serverFedTLayerReg import FedTLayerReg

def validate_args(args):
    """Reject unsupported data/model combinations before loading any data."""
    supported = {'Mnist': {'dnn', 'mclr'}, 'FMnist': {'dnn'}, 'Cifar10': {'cnn', 'VGG8', 'VGG11', 'VGG16', 'resnet18'}, 'Cifar100': {'VGG8', 'VGG11', 'VGG16', 'resnet18'}, 'SVHN': {'VGG8', 'resnet18'}, 'So2Sat': {'resnet18'}}
    if args.dataset not in supported or args.model not in supported[args.dataset]:
        raise ValueError(f'Unsupported dataset/model combination: {args.dataset}/{args.model}. See README.')
    if args.qat and (not (args.model == 'dnn' or (args.model == 'cnn' and args.dataset == 'Cifar10'))):
        raise ValueError('--qat is supported only for dnn and CIFAR10 cnn.')
    if args.num_users < 1 or not 0 < args.frac <= 1 or round(args.num_users * args.frac) < 1:
        raise ValueError('Require num_users>=1 and frac selecting at least one client.')
    if args.num_global_iters < 1 or args.local_epochs < 1 or args.times < 1 or (args.batch_size < 1):
        raise ValueError('Round, local update, repeat and batch counts must be positive.')
    if not all((np.isfinite(x) for x in (args.alpha, args.learning_rate, args.sign_loss_weight, args.cr, args.p0_star))) or args.alpha <= 0:
        raise ValueError('Numeric hyperparameters must be finite and alpha must be positive.')
    if args.T_count < 1 or not 0 < args.cr <= 1 or (not 0 <= args.p0_star <= 1) or (not args.learning_rate > 0):
        raise ValueError('Require T_count>=1, 0<cr<=1, 0<=p0_star<=1 and positive learning rate.')

def set_seed(seed=42):
    """固定所有随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main(args):
    validate_args(args)
    dataset = args.dataset
    model = args.model
    algorithm = args.algorithm
    device = args.device
    if dataset == 'So2Sat':
        from data.so2sat import input_channels
        args.so2sat_mode = getattr(args, 'so2sat_mode', 'fusion')
        so2sat_channels = input_channels(args.so2sat_mode)
        print(f'So2Sat input: {args.so2sat_mode}, {so2sat_channels} channels, 17 classes')
    base_seed = args.seed
    model_name = model
    for i in range(args.times):
        print('---------------Running time:------------', i)
        if model_name == 'resnet18':
            model = model_name
            args.seed = base_seed + i
            set_seed(args.seed)
        if model == 'mclr':
            model = (Mclr_Logistic().to(device), model)
        if model == 'cnn':
            model = ((QuantizedCifarNet() if args.qat else CifarNet()).to(device), model)
        if model == 'dnn':
            model = ((QuantizedDNN() if args.qat else DNN()).to(device), model)
        if model == 'VGG8':
            if dataset == 'Cifar10' or dataset == 'SVHN':
                model = (VGG(model).to(device), model)
            elif dataset == 'Cifar100':
                model = (VGG(model, num_clasees=100).to(device), model)
            else:
                print('Not deployment for', model, dataset, 'task.')
                raise ValueError()
        if model == 'VGG11':
            if dataset == 'Cifar10':
                model = (VGG(model).to(device), model)
            elif dataset == 'Cifar100':
                model = (VGG(model, num_clasees=100).to(device), model)
            else:
                print('Not deployment for', model, dataset, 'task.')
                raise ValueError()
        if model == 'VGG16':
            if dataset == 'Cifar10':
                model = (VGG(model).to(device), model)
            elif dataset == 'Cifar100':
                model = (VGG(model, num_clasees=100).to(device), model)
            else:
                print('Not deployment for', model, dataset, 'task.')
                raise ValueError()
        if model == 'resnet18':
            image_classes = {'Cifar10': 10, 'Cifar100': 100, 'SVHN': 10, 'So2Sat': 17}
            if dataset not in image_classes:
                raise ValueError(f'resnet18 requires a supported image classification dataset, got {dataset}.')
            model = (resnet18(num_classes=image_classes[dataset], pretrained=args.pretrained, in_channels=so2sat_channels if dataset == 'So2Sat' else 3).to(device), model)
        args.model = copy.deepcopy(model)
        if algorithm == 'FedTLayerReg':
            server = FedTLayerReg(args)
        if algorithm == 'FedTLayerReg_fast':
            from FLAlgorithms.servers.serverFedTLayerReg_fast import FedTLayerReg_fast
            server = FedTLayerReg_fast(args)
        server.train()
        server.test()
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Cifar10', choices=['Mnist', 'FMnist', 'Cifar10', 'Cifar100', 'SVHN', 'So2Sat'])
    parser.add_argument('--model', type=str, default='VGG8', choices=['dnn', 'mclr', 'cnn', 'VGG8', 'VGG11', 'VGG16', 'resnet18'])
    parser.add_argument('--so2sat_mode', choices=['fusion', 'sar', 'optical'], default='fusion', help='So2Sat only: paired SAR+optical (18ch), SAR (8ch), or optical (10ch)')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=0.1, help='Local learning rate')
    parser.add_argument('--num_global_iters', type=int, default=100)
    parser.add_argument('--local_epochs', type=int, default=20)
    parser.add_argument('--algorithm', type=str, default='FedTLayerReg', choices=['FedTLayerReg', 'FedTLayerReg_fast'])
    parser.add_argument('--alpha', type=float, default=10, help='0.1 to 100')
    parser.add_argument('--times', type=int, default=1, help='Num of Monte Carlo experiments')
    parser.add_argument('--gpu', type=int, default=0, help='Which GPU to run the experiments, -1 mean CPU, 0,1,2 for GPU')
    parser.add_argument('--num_users', type=int, default=20, help='number of users')
    parser.add_argument('--seed', type=int, default=123, help='set seed')
    parser.add_argument('--pretrained', nargs='?', const=True, default=False, help="Use pretrained model weights. If provided without a path, loads from PyTorch's official URL. If a path is provided, loads from the local file.")
    parser.add_argument('--qat', action='store_true', default=False, help='Select a QuantStub/DeQuantStub model variant for dnn or CIFAR10 cnn')
    parser.add_argument('--frac', type=float, default=1, help='the fraction of clients: C')
    parser.add_argument('--sign_loss_weight', type=float, default=0, help='weight of sign loss')
    parser.add_argument('--cr', type=float, default=0.1, help='compression rate')
    parser.add_argument('--p0_star', type=float, default=1, help='Proportion of middle interval for adaptive thresholds (pFedLMS)')
    parser.add_argument('--T_count', type=int, default=2, help='Number of adaptive thresholds per layer')
    args = parser.parse_args()
    set_seed(args.seed)
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')
    if args.gpu != -1 and torch.cuda.is_available():
        print(args.gpu)
        torch.cuda.set_device(args.gpu)
    print('=' * 80)
    print('Summary of training process:')
    print('Algorithm: {}'.format(args.algorithm))
    print('Batch size: {}'.format(args.batch_size))
    print('Learing rate       : {}'.format(args.learning_rate))
    print('Number of selected users      : {}'.format(args.num_users * args.frac))
    print('Number of global rounds       : {}'.format(args.num_global_iters))
    print('Number of local rounds       : {}'.format(args.local_epochs))
    print('Compressed Rate       : {}'.format(args.cr))
    if args.algorithm in ('FedTLayerReg', 'FedTLayerReg_fast'):
        print('T_count : {}'.format(args.T_count))
        print('Regularization Type       : clip')
        print('Projection       : Hadamard')
        print('Sign Loss Hyperparameter       : {}'.format(args.sign_loss_weight))
    print('Dataset       : {}'.format(args.dataset))
    print('Local Model       : {}'.format(args.model))
    print('Task Type       : classification')
    print('=' * 80)
    main(args=args)

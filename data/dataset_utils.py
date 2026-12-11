import torch
import numpy as np
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset, ConcatDataset
import os

def get_transforms(dataset_name):
    dataset_name = dataset_name.lower()
    if dataset_name == 'cifar10' or dataset_name == 'cifar100':
        transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.201))])
        transform_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.201))])
    elif dataset_name == 'mnist':
        transform_train = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,)), transforms.Lambda(lambda x: torch.flatten(x))])
        transform_test = transform_train
    elif dataset_name == 'fmnist':
        transform_train = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.286,), (0.353,)), transforms.Lambda(lambda x: torch.flatten(x))])
        transform_test = transform_train
    elif dataset_name == 'svhn':
        transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        transform_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    elif dataset_name == 'so2sat':
        transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])
        transform_test = transforms.Compose([])
    else:
        raise ValueError('Unknown dataset')
    return (transform_train, transform_test)

def get_full_datasets(dataset_name, root, transform_train, transform_test, so2sat_mode='fusion'):
    """
    full_train_view: transform_train
    full_test_view: transform_test
    """
    dataset_name = dataset_name.lower()
    if dataset_name == 'cifar10':
        train_part_tr = datasets.CIFAR10(f'{root}/Cifar10', train=True, download=True, transform=transform_train)
        test_part_tr = datasets.CIFAR10(f'{root}/Cifar10', train=False, download=True, transform=transform_train)
        full_train_view = ConcatDataset([train_part_tr, test_part_tr])
        train_part_te = datasets.CIFAR10(f'{root}/Cifar10', train=True, download=True, transform=transform_test)
        test_part_te = datasets.CIFAR10(f'{root}/Cifar10', train=False, download=True, transform=transform_test)
        full_test_view = ConcatDataset([train_part_te, test_part_te])
    elif dataset_name == 'cifar100':
        train_part_tr = datasets.CIFAR100(f'{root}/cifar100', train=True, download=True, transform=transform_train)
        test_part_tr = datasets.CIFAR100(f'{root}/cifar100', train=False, download=True, transform=transform_train)
        full_train_view = ConcatDataset([train_part_tr, test_part_tr])
        train_part_te = datasets.CIFAR100(f'{root}/cifar100', train=True, download=True, transform=transform_test)
        test_part_te = datasets.CIFAR100(f'{root}/cifar100', train=False, download=True, transform=transform_test)
        full_test_view = ConcatDataset([train_part_te, test_part_te])
    elif dataset_name == 'mnist':
        train_part = datasets.MNIST(f'{root}/Mnist', train=True, download=True, transform=transform_train)
        test_part = datasets.MNIST(f'{root}/Mnist', train=False, download=True, transform=transform_train)
        full_train_view = ConcatDataset([train_part, test_part])
        full_test_view = full_train_view
    elif dataset_name == 'fmnist':
        train_part = datasets.FashionMNIST(f'{root}/FMnist', train=True, download=True, transform=transform_train)
        test_part = datasets.FashionMNIST(f'{root}/FMnist', train=False, download=True, transform=transform_train)
        full_train_view = ConcatDataset([train_part, test_part])
        full_test_view = full_train_view
    elif dataset_name == 'svhn':
        train_part_tr = datasets.SVHN(f'{root}/SVHN', split='train', download=True, transform=transform_train)
        test_part_tr = datasets.SVHN(f'{root}/SVHN', split='test', download=True, transform=transform_train)
        full_train_view = ConcatDataset([train_part_tr, test_part_tr])
        train_part_te = datasets.SVHN(f'{root}/SVHN', split='train', download=True, transform=transform_test)
        test_part_te = datasets.SVHN(f'{root}/SVHN', split='test', download=True, transform=transform_test)
        full_test_view = ConcatDataset([train_part_te, test_part_te])
    elif dataset_name == 'so2sat':
        from data.so2sat import So2Sat, prepare_so2sat
        so2sat_root = os.path.join(root, 'So2Sat')
        prepare_so2sat(so2sat_root, mode=so2sat_mode)
        full_train_view = ConcatDataset([So2Sat(so2sat_root, split, transform_train, mode=so2sat_mode) for split in ('train', 'test')])
        full_test_view = ConcatDataset([So2Sat(so2sat_root, split, transform_test, mode=so2sat_mode) for split in ('train', 'test')])
    else:
        raise ValueError('Unknown dataset')
    return (full_train_view, full_test_view)

def get_labels_from_concat_dataset(concat_dataset):
    all_labels = []
    for dataset in concat_dataset.datasets:
        if hasattr(dataset, 'targets'):
            all_labels.append(np.array(dataset.targets))
        elif hasattr(dataset, 'labels'):
            all_labels.append(np.array(dataset.labels))
        elif hasattr(dataset, 'train_labels'):
            all_labels.append(dataset.train_labels.numpy())
        else:
            raise AttributeError('Dataset has no targets/labels attribute.')
    return np.concatenate(all_labels)

def generate_dirichlet_proportions(y_total, n_nets, alpha=0.5, min_require_size=10, seed=42):
    np.random.seed(seed)
    n_total = y_total.shape[0]
    K = np.max(y_total) + 1
    print(f'Generating Dirichlet Proportions based on TOTAL Data (Train+Test)...')
    while True:
        current_proportions = []
        simulated_idx_batch = [[] for _ in range(n_nets)]
        for k in range(K):
            idx_k = np.where(y_total == k)[0]
            proportions = np.random.dirichlet(np.repeat(alpha, n_nets))
            proportions = np.array([p * (len(idx_j) < n_total / n_nets) for p, idx_j in zip(proportions, simulated_idx_batch)])
            p_sum = proportions.sum()
            if p_sum > 0:
                proportions = proportions / p_sum
            else:
                proportions = np.array([1 / n_nets] * n_nets)
            current_proportions.append(proportions)
            split_points = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            idx_batch_split = np.split(idx_k, split_points)
            for i in range(n_nets):
                simulated_idx_batch[i].extend(idx_batch_split[i])
        min_size = min([len(idx_j) for idx_j in simulated_idx_batch])
        if min_size >= min_require_size:
            print(f'Proportions generated successfully. Min client size: {min_size}')
            return current_proportions
        else:
            continue

def partition_via_proportions(y, proportions_matrix, n_nets, seed=42):
    np.random.seed(seed)
    K = np.max(y) + 1
    net_dataidx_map = {}
    idx_batch = [[] for _ in range(n_nets)]
    for k in range(K):
        idx_k = np.where(y == k)[0]
        np.random.shuffle(idx_k)
        proportions = proportions_matrix[k]
        split_points = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        idx_batch_split = np.split(idx_k, split_points)
        for i in range(n_nets):
            idx_batch[i] += idx_batch_split[i].tolist()
    for j in range(n_nets):
        np.random.shuffle(idx_batch[j])
        net_dataidx_map[j] = idx_batch[j]
    return net_dataidx_map


def get_dataloader_PFL(dataset_name, n_users, batch_size, alpha=0.5, seed=42, root='./data', train_ratio=0.75, so2sat_mode='fusion'):
    transform_train, transform_test = get_transforms(dataset_name)
    full_train_view, full_test_view = get_full_datasets(dataset_name, root, transform_train, transform_test, so2sat_mode=so2sat_mode)
    y_total = get_labels_from_concat_dataset(full_train_view)
    unique_classes = np.unique(y_total)
    print(f'1. 原始数据集一共加载了 {len(unique_classes)} 个类别！')
    print(f'   最大标签值是: {max(y_total)}')
    proportions_matrix = generate_dirichlet_proportions(y_total, n_users, alpha, min_require_size=10, seed=seed)
    print(f'2. Dirichlet 划分矩阵的形状是: {np.array(proportions_matrix).shape}')
    print('Partitioning Total Data...')
    user_global_indices = partition_via_proportions(y_total, proportions_matrix, n_users, seed=seed)
    train_loaders = []
    test_loaders = []
    train_user_groups = {}
    num_workers = 0 if dataset_name.lower() == 'so2sat' and os.name == 'nt' else 2
    for i in range(n_users):
        indices = user_global_indices[i]
        train_user_groups[i] = indices
        np.random.shuffle(indices)
        num_samples = len(indices)
        train_len = int(num_samples * train_ratio)
        idx_train = indices[:train_len]
        idx_test = indices[train_len:]
        subset_train = Subset(full_train_view, idx_train)
        subset_test = Subset(full_test_view, idx_test)
        loader_train = DataLoader(subset_train, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        loader_test = DataLoader(subset_test, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        train_loaders.append(loader_train)
        test_loaders.append(loader_test)
    return (train_loaders, test_loaders, train_user_groups)

# pFedLMS

[中文说明](README_CN.md) | English

This repository contains the official PyTorch implementation of the 2026 **Information Fusion** paper **"Communication-Efficient Personalized Federated Learning via Layer-Wise Multi-Threshold Random Sketching" (pFedLMS)**.

Personalized federated learning with multi-threshold sign alignment and layer-wise Hadamard sketches.
The following algorithms are available:

| Algorithm | Purpose |
| --- | --- |
| `FedTLayerReg` | Original layer-wise pFedLMS implementation |
| `FedTLayerReg_fast` | Accelerated training with cached projections and batched threshold operations |

## Repository layout

```text
FLAlgorithms/
  servers/       # two algorithms and their shared server base
  users/         # two clients and their shared userbase.py
  trainmodel/    # DNN, CNN, VGG and ResNet models
  utils/         # optimizers and projection helpers
data/            # data loading and So2Sat preparation code
main.py
requirements.txt
environment.yml
README.md
README_CN.md
.gitignore
```

## Installation

Run from the repository root:

```bash
conda env create -f environment.yml
conda activate pfedlms
python main.py --help
```

Alternatively, create a Python environment and run `python -m pip install -r requirements.txt`.
The environment uses Python 3.12. Select a compatible PyTorch/torchvision build for your machine. GPU execution requires a CUDA-enabled build; `--gpu -1` selects CPU.

## Running the experiments

The commands below are usage examples; adjust the training hyperparameters for your experiment.

MNIST：

```bash
python main.py --algorithm FedTLayerReg_fast --dataset Mnist --model dnn --gpu 0 --alpha 0.1 --batch_size 64 --learning_rate 0.1 --num_global_iters 300 --local_epochs 20 --T_count 7 --sign_loss_weight 0.05 --cr 0.1
```

**Fashion-MNIST**：

```bash
python main.py --algorithm FedTLayerReg_fast --dataset FMnist --model dnn --gpu 0 --alpha 0.1 --batch_size 64 --learning_rate 0.1 --num_global_iters 300 --local_epochs 20 --T_count 7 --sign_loss_weight 0.05 --cr 0.1
```

**SVHN**：

```bash
python main.py --algorithm FedTLayerReg_fast --dataset SVHN --model VGG8 --gpu 0 --alpha 0.1 --batch_size 64 --learning_rate 0.05 --num_global_iters 300 --local_epochs 50 --T_count 7 --sign_loss_weight 0.1 --cr 0.1
```

CIFAR10：

```bash
python main.py --algorithm FedTLayerReg_fast --dataset Cifar10 --model VGG8 --gpu 0 --alpha 0.1 --batch_size 64 --learning_rate 0.05 --num_global_iters 300 --local_epochs 50 --T_count 7 --sign_loss_weight 0.1 --cr 0.1
```

CIFAR100：

```bash
python main.py --algorithm FedTLayerReg_fast --dataset Cifar100 --model VGG8 --gpu 0 --alpha 0.1 --batch_size 64 --learning_rate 0.1 --num_global_iters 350 --local_epochs 35 --T_count 7 --sign_loss_weight 0.05 --cr 0.1
```

So2Sat：

```bash
python main.py --algorithm FedTLayerReg_fast --dataset So2Sat --model resnet18 --so2sat_mode fusion --gpu 0 --alpha 0.1 --batch_size 64 --learning_rate 0.1 --num_global_iters 200 --local_epochs 15 --T_count 7 --sign_loss_weight 0.05 --cr 0.1
```

To run the original implementation, replace `--algorithm FedTLayerReg_fast` with `--algorithm FedTLayerReg`.

## Data and evaluation

The standard loader downloads MNIST, Fashion-MNIST, CIFAR10, CIFAR100 and SVHN under `./data` when needed. So2Sat preparation is in `data/so2sat.py`; use ResNet18 and `--so2sat_mode fusion`, `sar` or `optical`.

## Supported configurations

| Dataset | Models |
| --- | --- |
| MNIST | `dnn`, `mclr` |
| Fashion-MNIST | `dnn` |
| CIFAR10 | `cnn`, `VGG8`, `VGG11`, `VGG16`, `resnet18` |
| CIFAR100 | `VGG8`, `VGG11`, `VGG16`, `resnet18` |
| SVHN | `VGG8`, `resnet18` |
| So2Sat | `resnet18` |

## Citation

If you find this work useful, please cite:

```bibtex
@article{ZHANG2026105054,
  title = {Communication-Efficient Personalized Federated Learning via Layer-Wise Multi-Threshold Random Sketching},
  journal = {Information Fusion},
  pages = {105054},
  year = {2026},
  issn = {1566-2535},
  doi = {https://doi.org/10.1016/j.inffus.2026.105054},
  url = {https://www.sciencedirect.com/science/article/pii/S1566253526009292},
  author = {Xu Zhang and Xingyu Hou and Jiacheng Cheng and Kaiyuan Feng and Maoguo Gong},
}
```

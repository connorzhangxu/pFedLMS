# pFedLMS

中文说明 | [English](README.md)

本仓库提供发表于 **Information Fusion（2026）** 的论文 **《Communication-Efficient Personalized Federated Learning via Layer-Wise Multi-Threshold Random Sketching》（pFedLMS）** 的官方 PyTorch 实现。

本项目实现基于多阈值符号对齐与逐层 Hadamard 草图的个性化联邦学习。支持以下算法：

| 算法名称 | 用途 |
| --- | --- |
| `FedTLayerReg` | 初始的逐层 pFedLMS 实现 |
| `FedTLayerReg_fast` | 通过投影缓存、阈值批处理等方式加速训练 |

## 目录结构

```text
FLAlgorithms/
  servers/       # 两个算法及共享服务器基类
  users/         # 两个客户端实现及共享基类 userbase.py
  trainmodel/    # DNN、CNN、VGG、ResNet 模型
  utils/         # 优化器和投影工具
data/            # 数据加载与 So2Sat 准备代码
main.py
requirements.txt
environment.yml
README.md
README_CN.md
.gitignore
```

## 安装环境

在仓库根目录执行：

```bash
conda env create -f environment.yml
conda activate pfedlms
python main.py --help
```

也可以自行创建 Python 环境后执行 `python -m pip install -r requirements.txt`。
环境使用 Python 3.12。请为训练机器选择匹配的 PyTorch/torchvision 构建。GPU 训练需要 CUDA 版本，使用 `--gpu -1` 可在 CPU 上运行。

## 运行实验

以下命令为运行示例，训练超参数可按实验配置调整。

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

如需运行初始版，将 `--algorithm FedTLayerReg_fast` 改为 `--algorithm FedTLayerReg`。

## 数据与评估

标准加载器按需下载 MNIST、Fashion-MNIST、CIFAR10、CIFAR100、SVHN，并保存在 `./data` 下。So2Sat 准备代码位于 `data/so2sat.py`，使用 ResNet18，并通过 `--so2sat_mode fusion`、`sar` 或 `optical` 选择输入模态。

## 支持的配置

| 数据集 | 模型 |
| --- | --- |
| MNIST | `dnn`、`mclr` |
| Fashion-MNIST | `dnn` |
| CIFAR10 | `cnn`、`VGG8`、`VGG11`、`VGG16`、`resnet18` |
| CIFAR100 | `VGG8`、`VGG11`、`VGG16`、`resnet18` |
| SVHN | `VGG8`、`resnet18` |
| So2Sat | `resnet18` |

## Citation

如果本项目对您的研究有帮助，请引用：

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

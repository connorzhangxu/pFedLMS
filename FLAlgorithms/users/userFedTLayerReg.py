import torch
import torch.nn as nn
from torch.distributions import Normal
from FLAlgorithms.users.userbase import User
from FLAlgorithms.utils.optimizer import MyOptimizerTLayerReg
from FLAlgorithms.utils.quant import multi_threshold_sign_alignment
from FLAlgorithms.utils.hadamard import fast_hadamard_transform, pad_tensor

def calculate_multi_thresholds_layer(mu_glob, sigma2_glob, p0_star, T):
    """根据全局均值和方差 按分位数计算T个阈值"""
    sigma_glob = torch.sqrt(sigma2_glob)
    norm = Normal(0, 1)
    thresholds = []
    p_end = (1.0 + p0_star) / 2.0
    p_start = 1.0 - p_end
    total_p_span = p_end - p_start
    step = total_p_span / (T + 1)
    for k in range(1, T + 1):
        target_p = p_start + k * step
        p_tensor = torch.tensor(target_p).to(mu_glob.device)
        val = mu_glob + norm.icdf(p_tensor) * sigma_glob
        thresholds.append(val)
    thresholds_tensor = torch.stack(thresholds).sort().values
    return thresholds_tensor

class UserFedTLayerReg(User):

    def __init__(self, args, numeric_id, train_data, test_data):
        super().__init__(args, numeric_id, train_data, test_data)
        self.loss = nn.NLLLoss()
        if args.model[1] == 'resnet18':
            self.loss = nn.CrossEntropyLoss()
        self.weight = args.sign_loss_weight if 'sign_loss_weight' in args else 0.5
        self.p0_star = args.p0_star if 'p0_star' in args else 1
        self.T_count = args.T_count if 'T_count' in args else 2
        self.target_layers = [m for m in self.model.modules() if any((p.requires_grad for p in m.parameters(recurse=False)))]
        self.outers_list = self._generate_layerwise_outers(args, round_idx=0)
        self.global_net = []
        self.thresholds = []

    def _generate_layerwise_outers(self, args, round_idx, seed=42):
        """
        生成并存储逐层 Hadamard 投影参数。
        """
        outers_list = []
        for layer_id, module in enumerate(self.target_layers):
            params = [p.view(-1) for p in module.parameters(recurse=False) if p.requires_grad]
            w_l = torch.cat(params, dim=0)
            new_seed = seed + layer_id + round_idx * 1000
            w_padded, original_n = pad_tensor(w_l)
            outers_list.append({'original_shape': original_n, 'padding_shape': w_padded.numel(), 'com_rate': args.cr, 'seed': new_seed})
        return outers_list

    def get_local_stats(self):
        """计算并返回逐层的局部均值和方差"""
        layerwise_stats = []
        for layer_id, module in enumerate(self.target_layers):
            params = [p.view(-1) for p in module.parameters(recurse=False) if p.requires_grad]
            temp_flat = torch.cat(params, dim=0)
            fht_params = self.outers_list[layer_id]
            outer_product = fast_hadamard_transform(temp_flat, seed=fht_params['seed'], com_rate=fht_params['com_rate'])
            mu_k_l = outer_product.mean().item()
            sigma_k_sq_l = outer_product.var(unbiased=False).item()
            layerwise_stats.append({'mu_k': mu_k_l, 'sigma_k_sq': sigma_k_sq_l, 'client_weight': self.train_samples})
        return layerwise_stats

    def calculate_layerwise_thresholds(self, global_stats):
        """
        客户端本地计算逐层T阈值
        global_stats: list of stat dictionaries from server
        """
        if not global_stats:
            return []
        thresholds_tensors = []
        p0_star = self.p0_star
        T_count = self.T_count
        for stat_dict in global_stats:
            mu_glob_l = torch.tensor(stat_dict['mu_glob'], device=self.device)
            sigma2_glob_l = torch.tensor(stat_dict['sigma2_glob'], device=self.device)
            layer_thresholds = calculate_multi_thresholds_layer(mu_glob_l, sigma2_glob_l, p0_star, T_count)
            thresholds_tensors.append(layer_thresholds)
        self.thresholds = [tuple(t.detach().cpu().tolist()) for t in thresholds_tensors]
        return thresholds_tensors

    def quant_model(self, thresholds=None):
        """用于第二轮传输：逐层生成量化符号"""
        if thresholds is None:
            thresholds = self.thresholds
        quant_results = []
        for layer_id, module in enumerate(self.target_layers):
            params = [p.view(-1) for p in module.parameters(recurse=False) if p.requires_grad]
            temp_flat = torch.cat(params, dim=0)
            current_layer_thresholds = thresholds[layer_id]
            fht_params = self.outers_list[layer_id]
            outer_product = fast_hadamard_transform(temp_flat, seed=fht_params['seed'], com_rate=fht_params['com_rate'])
            layer_signs = multi_threshold_sign_alignment(outer_product, current_layer_thresholds)
            quant_results.append(layer_signs)
        return {'signs_list': quant_results, 'client_weight': self.train_samples}

    def train(self, args, seed=42, round_idx=0, global_stats=None, global_consensus_vectors=None):
        self.outers_list = self._generate_layerwise_outers(args, round_idx=round_idx, seed=seed)
        if global_stats is None and global_consensus_vectors is None:
            if not hasattr(self, 'optimizer'):
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.5)
                self.model.train()
                total_loss = 0.0
                for _ in range(50):
                    X, y = self.get_next_train_batch()
                    if X.dim() == 4 and X.shape[-1] in [1, 3]:
                        X = X.permute(0, 3, 1, 2)
                    self.optimizer.zero_grad()
                    out = self.model(X)
                    loss = self.loss(out, y)
                    loss.backward()
                    total_loss += loss.item()
                    self.optimizer.step()
                self.optimizer = MyOptimizerTLayerReg(self.model.parameters(), lr=self.learning_rate, momentum=0.5, lamda=self.weight, weight_decay=1e-05)
            else:
                total_loss = 0.0
            stats_list = self.get_local_stats()
            return (total_loss, {'stats_list': stats_list, 'client_weight': self.train_samples})
        if global_stats is not None and global_consensus_vectors is None:
            self.calculate_layerwise_thresholds(global_stats)
            quant_results = self.quant_model(thresholds=self.thresholds)
            return (0.0, {'signs_list': quant_results['signs_list'], 'client_weight': self.train_samples})
        if global_consensus_vectors is not None:
            layerwise_thresholds_tensors = self.calculate_layerwise_thresholds(global_stats)
            self.global_net = global_consensus_vectors
            LOSS = 0
            self.model.train()
            for _ in range(self.local_epochs):
                X, y = self.get_next_train_batch()
                if X.dim() == 4 and X.shape[-1] in [1, 3]:
                    X = X.permute(0, 3, 1, 2)
                self.optimizer.zero_grad()
                output = self.model(X)
                loss = self.loss(output, y)
                LOSS += loss.item()
                loss.backward()
                self.optimizer.step_hadamard_per_layer(global_net=self.global_net, outers_list=self.outers_list, thresholds_list=layerwise_thresholds_tensors, target_layers=self.target_layers)
            return (LOSS, {'client_weight': self.train_samples})

    def test(self):
        self.model.eval()
        test_acc = 0
        total_samples = 0
        with torch.no_grad():
            for batch in self.testloader:
                x, y = (batch[0].to(self.device), batch[1].to(self.device))
                if x.dim() == 4:
                    if x.shape[1] != 3 and x.shape[3] == 3:
                        x = x.permute(0, 3, 1, 2)
                output = self.model(x)
                test_acc += torch.sum(torch.argmax(output, dim=1) == y).item()
                total_samples += y.shape[0]
        if total_samples == 0:
            return (0, 0)
        return (test_acc, total_samples)

    def train_error_and_loss(self):
        self.model.eval()
        train_acc = 0
        loss = 0
        total_samples = 0
        with torch.no_grad():
            for x, y in self.trainloader:
                x, y = (x.to(self.device), y.to(self.device))
                if x.dim() == 4:
                    if x.shape[1] != 3 and x.shape[3] == 3:
                        x = x.permute(0, 3, 1, 2)
                output = self.model(x)
                train_acc += torch.sum(torch.argmax(output, dim=1) == y).item()
                loss += self.loss(output, y)
                total_samples += y.shape[0]
        if total_samples == 0:
            return (0, 0, 0)
        return (train_acc, loss, total_samples)

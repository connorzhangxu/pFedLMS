import torch
import os
from FLAlgorithms.users.userFedTLayerReg import UserFedTLayerReg
from FLAlgorithms.servers.serverbase import Server
import numpy as np
import math
import json

class FedTLayerReg(Server):

    def __init__(self, args):
        super().__init__(args)
        self.users = []
        for i in range(args.num_users):
            user_train_loader = self.train_loaders[i]
            user_test_loader = self.test_loaders[i]
            user = UserFedTLayerReg(args, i, user_train_loader, user_test_loader)
            self.users.append(user)
        total_users = len(self.users)
        self.communication_list = []
        self.args = args
        self.total_users = total_users
        self.device = args.device
        self.L = None
        self.global_consensus_vectors = None
        self.global_stats = None
        print('Finished creating FedTLayerReg server.')

    def _count_trainable_layers(self):
        """计算模型中 requires_grad=True 的参数块数量，用于初始化列表大小"""
        count = 0
        for module in self.model.modules():
            if any((p.requires_grad for p in module.parameters(recurse=False))):
                count += 1
        return count

    def _initialize_stats(self, L):
        """初始化全局统计量列表"""
        return [{'mu_glob': 0.0, 'sigma2_glob': 0.0, 'total_weight': 0.0} for _ in range(L)]

    def aggregate_local_moments(self, layerwise_stats):
        """
        聚合所有客户端发送的局部逐层统计量，计算全局逐层统计量 self.global_stats
        Args:
            layerwise_stats_list: 客户端返回的逐层统计量列表 (list of list of dicts)
        Returns:
            list: 逐层全局统计量字典列表 self.global_stats
        """
        L = self.L
        for l in range(L):
            total_weight = 0.0
            weighted_mu_sum = 0.0
            local_stats = []
            for client_stats in layerwise_stats:
                stats = client_stats[l]
                local_stats.append(stats)
                w_k = stats['client_weight']
                mu_k = stats['mu_k']
                weighted_mu_sum += mu_k * w_k
                total_weight += w_k
            mu_glob = weighted_mu_sum / total_weight if total_weight > 0 else 0.0
            weighted_sigma_sq_sum = 0.0
            for stats in local_stats:
                w_k = stats['client_weight']
                mu_k = stats['mu_k']
                sigma_k_sq = stats['sigma_k_sq']
                weighted_sigma_sq_sum += w_k * (sigma_k_sq + (mu_k - mu_glob) ** 2)
            sigma2_glob = weighted_sigma_sq_sum / total_weight if total_weight > 0 else 0.0
            self.global_stats[l]['mu_glob'] = mu_glob
            self.global_stats[l]['sigma2_glob'] = sigma2_glob
            self.global_stats[l]['total_weight'] = total_weight

    def generate_adaptive_thresholds(self):
        """返回逐层全局统计量列表"""
        stats_list = []
        for stat_dict in self.global_stats:
            stats_list.append({'mu_glob': stat_dict['mu_glob'], 'sigma2_glob': stat_dict['sigma2_glob']})
        return stats_list

    def calculate_communication_cost(self):
        """
        返回: upload_cost_bytes, download_cost_bytes (单轮总计，单位为 Byte)
        """
        T = getattr(self.args, 'T_count', 2)
        bits_per_symbol = math.ceil(math.log2(T + 1))
        sample_user = self.selected_users[0]
        M_total = 0
        for layer_info in sample_user.outers_list:
            current_M = int(layer_info['padding_shape'] * layer_info['com_rate'])
            M_total += current_M
        phase1_cost_per_user = self.L * 2 * 4
        phase2_3_cost_per_user = M_total * bits_per_symbol / 8.0
        upload_per_user = phase1_cost_per_user + phase2_3_cost_per_user
        download_per_user = phase1_cost_per_user + phase2_3_cost_per_user
        num_selected = len(self.selected_users)
        total_upload = num_selected * upload_per_user
        total_download = num_selected * download_per_user
        return (total_upload, total_download)

    def _aggregate_multi_threshold_signs_layerwise(self, client_signs_list, weights):
        L = self.L
        device = self.device
        weights_tensor = torch.tensor(weights, device=device).view(-1, 1)
        global_vectors = []
        for l in range(L):
            T = len(client_signs_list[0][l])
            v_consensus_list = []
            for i in range(T):
                all_client_signs = torch.stack([c[l][i].to(device).view(-1) for c in client_signs_list])
                v_agg = torch.sum(all_client_signs * weights_tensor, dim=0)
                v_consensus_list.append(torch.sign(v_agg).view_as(client_signs_list[0][l][i]))
            global_vectors.append(tuple(v_consensus_list))
        return global_vectors

    def train(self):
        seed = 42
        if self.L is None:
            self.L = self._count_trainable_layers()
            self.global_stats = self._initialize_stats(self.L)
            print(f'[Init] Layer count L = {self.L}')
        for glob_iter in range(self.num_glob_iters):
            print('-------------Round number: ', glob_iter, ' -------------')
            self.selected_users = self.select_users(glob_iter, round(self.num_users * self.frac))
            print('Number of users / total users:', round(self.num_users * self.frac), ' / ', self.total_users)
            client_stats_results = []
            for user in self.selected_users:
                _, rest = user.train(args=self.args, seed=seed, round_idx=glob_iter, global_stats=None, global_consensus_vectors=None)
                client_stats_results.append(rest)
            all_stats = [r['stats_list'] for r in client_stats_results]
            self.aggregate_local_moments(all_stats)
            stats_to_send = self.generate_adaptive_thresholds()
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            print(f'[Phase 1] Global stats aggregated.')
            client_signs_results = []
            for user in self.selected_users:
                _, rest = user.train(args=self.args, seed=seed, round_idx=glob_iter, global_stats=stats_to_send, global_consensus_vectors=None)
                client_signs_results.append(rest)
            client_weights = [r['client_weight'] for r in client_signs_results]
            total_samples = sum(client_weights)
            weights = [w / total_samples for w in client_weights]
            client_signs_list = [r['signs_list'] for r in client_signs_results]
            self.global_consensus_vectors = self._aggregate_multi_threshold_signs_layerwise(client_signs_list, weights)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            print(f'[Phase 2] Global consensus vectors updated.')
            for user in self.selected_users:
                _, _ = user.train(args=self.args, seed=seed, round_idx=glob_iter, global_stats=stats_to_send, global_consensus_vectors=self.global_consensus_vectors)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            print(f'[Phase 3] Training finished.')
            upload_cost, download_cost = self.calculate_communication_cost()
            round_comm_bits = (upload_cost + download_cost) / (1024 * 1024)
            self.communication_list.append(round_comm_bits)
            print(f'Round {glob_iter} Communication Cost: {round_comm_bits:.4f} MB')
            self.evaluate()
            self.save_round_metrics()

    def test(self):
        """Evaluate each client model on its local test data."""
        num_samples = []
        tot_correct = []
        par_sparsity = []
        for c in self.users:
            ct, ns = c.test()
            tot_correct.append(ct * 1.0)
            num_samples.append(ns)
            par_sparsity.append(c.sparsity * 1.0)
        ids = [c.id for c in self.users]
        return (ids, num_samples, tot_correct, par_sparsity)

    def train_error_and_loss(self):
        num_samples = []
        tot_correct = []
        losses = []
        for c in self.users:
            ct, cl, ns = c.train_error_and_loss()
            tot_correct.append(ct * 1.0)
            num_samples.append(ns)
            losses.append(cl * 1.0)
        ids = [c.id for c in self.users]
        return (ids, num_samples, tot_correct, losses)

    def evaluate(self):
        stats = self.test()
        stats_train = self.train_error_and_loss()
        glob_acc = np.sum(stats[2]) * 1.0 / np.sum(stats[1])
        train_acc = np.sum(stats_train[2]) * 1.0 / np.sum(stats_train[1])
        train_loss = sum([x * y for x, y in zip(stats_train[1], stats_train[3])]).item() / np.sum(stats_train[1])
        self.rs_glob_acc.append(glob_acc)
        self.rs_train_acc.append(train_acc)
        self.rs_train_loss.append(train_loss)
        print(f'Test Acc: {glob_acc * 100:.2f}%')
        print(f'Average Loss: {train_loss:.4f}')

    def save_round_metrics(self):
        """保存每一轮的 test_acc 和 train_loss 到本地文件"""
        save_dir = './metrics_results'
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        dataset = self.result_dataset
        algo = self.args.algorithm
        t_count = getattr(self.args, 'T_count', 'None')
        weight = getattr(self.args, 'sign_loss_weight', 'None')
        lr = self.args.learning_rate
        file_name = f'{dataset}_{algo}_T{t_count}_W{weight}_LR{lr}.json'
        file_path = os.path.join(save_dir, file_name)
        save_data = {'test_acc': self.rs_glob_acc, 'train_loss': self.rs_train_loss}
        if self.dataset == 'So2Sat':
            save_data['so2sat_config'] = self.so2sat_config
        with open(file_path, 'w') as f:
            json.dump(save_data, f, indent=4)

"""Training-only acceleration of the legacy three-phase pFedLMS client.

Keep legacy sampling, sign(0)=0, SGD, losses, seeds and inverse scaling.
No codecs, replicas, paired baselines or profiling are executed.
"""
import torch
from FLAlgorithms.users.userFedTLayerReg import UserFedTLayerReg
from FLAlgorithms.utils.hadamard import CachedProjection
from FLAlgorithms.utils.optimizer import FastOptimizer

class UserFedTLayerReg_fast(UserFedTLayerReg):

    def __init__(self, args, numeric_id, train_data, test_data):
        if args.T_count < 1 or not 0 < args.cr <= 1:
            raise ValueError('Require T_count >= 1 and 0 < cr <= 1.')
        super().__init__(args, numeric_id, train_data, test_data)
        if any((p.dtype != torch.float32 for p in self.model.parameters() if p.requires_grad)):
            raise ValueError('FedTLayerReg_fast currently preserves the legacy float32 training path only.')
        self._round_key = None
        self.operators = []
        self._cache = []
        self._cache_versions = []
        self._threshold_key = None
        self.threshold_tensors = []
        end = (1.0 + self.p0_star) / 2.0
        start = 1.0 - end
        step = (end - start) / (self.T_count + 1)
        probabilities = torch.tensor([start + k * step for k in range(1, self.T_count + 1)])
        self._quantiles = torch.distributions.Normal(0, 1).icdf(probabilities.to(self.device))

    def _generate_layerwise_outers(self, args, round_idx, seed=42):
        result = []
        for layer_id, module in enumerate(self.target_layers):
            n = sum((p.numel() for p in module.parameters(recurse=False) if p.requires_grad))
            result.append(dict(original_shape=n, padding_shape=1 << (n - 1).bit_length(), com_rate=args.cr, seed=seed + layer_id + round_idx * 1000))
        return result

    def _prepare_round(self, args, round_idx, seed):
        key = (round_idx, seed, args.cr)
        if key == self._round_key:
            return
        self.outers_list = self._generate_layerwise_outers(args, round_idx, seed)
        self.operators = [CachedProjection(info['original_shape'], info['com_rate'], info['seed'], self.device, torch.float32) for info in self.outers_list]
        self._round_key = key
        self._threshold_key = None
        self._invalidate_projections()

    def _invalidate_projections(self):
        self._cache = [None] * len(self.operators)
        self._cache_versions = [None] * len(self.operators)

    def _versions(self, layer_id):
        return tuple((p._version for p in self.target_layers[layer_id].parameters(recurse=False) if p.requires_grad))

    @torch.no_grad()
    def _projection(self, layer_id):
        operator = self.operators[layer_id]
        versions = self._versions(layer_id)
        if self._cache[layer_id] is None or self._cache_versions[layer_id] != versions:
            params = [p.reshape(-1) for p in self.target_layers[layer_id].parameters(recurse=False) if p.requires_grad]
            self._cache[layer_id] = operator.forward(torch.cat(params))
            self._cache_versions[layer_id] = versions
        else:
            operator.restore_forward_rng()
        return self._cache[layer_id]

    @torch.no_grad()
    def get_local_stats(self):
        values = [self._projection(i) for i in range(len(self.operators))]
        moments = torch.stack([torch.stack((z.mean(), z.var(unbiased=False))) for z in values])
        return [dict(mu_k=mu, sigma_k_sq=var, client_weight=self.train_samples) for mu, var in moments.cpu().tolist()]

    @torch.no_grad()
    def calculate_layerwise_thresholds(self, global_stats):
        if not global_stats:
            return []
        key = tuple(((s['mu_glob'], s['sigma2_glob']) for s in global_stats))
        if key != self._threshold_key:
            moments = torch.tensor(key, device=self.device)
            thresholds = (self._quantiles[None, :] * moments[:, 1:].sqrt() + moments[:, :1]).sort(dim=1).values
            self.threshold_tensors = list(thresholds.unbind(0))
            self.thresholds = [tuple(row.unbind(0)) for row in self.threshold_tensors]
            self._threshold_key = key
        return self.threshold_tensors

    @torch.no_grad()
    def quant_model(self, thresholds=None):
        thresholds = self.thresholds if thresholds is None else thresholds
        results = []
        for layer_id, layer_thresholds in enumerate(thresholds):
            z = self._projection(layer_id)
            tau = torch.stack([torch.as_tensor(t, device=z.device, dtype=z.dtype) for t in layer_thresholds])
            rows = []
            width = max(1, (1 << 20) // max(z.numel(), 1))
            for tile in tau.split(width):
                rows.extend(torch.sign(z[None, :] - tile[:, None]).unbind(0))
            if self.operators[layer_id].padded > 1:
                rows = [row.reshape(1, -1) for row in rows]
            results.append(tuple(rows))
        return dict(signs_list=results, client_weight=self.train_samples)

    def _updates(self, steps, *, initial=False):
        self.model.train()
        loss_sum = torch.zeros((), device=self.device, dtype=torch.float64)
        if not initial:
            consensus = [torch.stack(layer).reshape(len(layer), -1) for layer in self.global_net]
            sums = [layer.sum(dim=0) for layer in consensus]
        for _ in range(steps):
            x, y = self.get_next_train_batch()
            if x.dim() == 4 and x.shape[-1] in [1, 3]:
                x = x.permute(0, 3, 1, 2)
            self.optimizer.zero_grad()
            loss = self.loss(self.model(x), y)
            loss_sum.add_(loss.detach())
            loss.backward()
            if initial:
                self.optimizer.step()
            else:
                self.optimizer.step_cached(thresholds_list=self.threshold_tensors, target_layers=self.target_layers, operators=self.operators, projection=self._projection, consensus_sums=sums)
            self._invalidate_projections()
        return loss_sum.item()

    def train(self, args, seed=42, round_idx=0, global_stats=None, global_consensus_vectors=None):
        self._prepare_round(args, round_idx, seed)
        if global_stats is None and global_consensus_vectors is None:
            total_loss = 0.0
            if not hasattr(self, 'optimizer'):
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.5)
                total_loss = self._updates(50, initial=True)
                self.optimizer = FastOptimizer(self.model.parameters(), lr=self.learning_rate, momentum=0.5, lamda=self.weight, weight_decay=1e-05)
            return (total_loss, dict(stats_list=self.get_local_stats(), client_weight=self.train_samples))
        self.calculate_layerwise_thresholds(global_stats)
        if global_consensus_vectors is None:
            return (0.0, self.quant_model())
        self.global_net = global_consensus_vectors
        loss = self._updates(self.local_epochs)
        return (loss, dict(client_weight=self.train_samples))

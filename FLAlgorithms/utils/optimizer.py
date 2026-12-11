"""Original and accelerated pFedLMS optimizers."""
import torch
from .hadamard import fast_hadamard_transform, fast_hadamard_transform_inverse
THRESHOLD_TILE_ELEMENTS = 1 << 20

def clip(x, low=-1.0, high=1.0):
    return torch.clamp(x, min=low, max=high)

class MyOptimizerTLayerReg(torch.optim.Optimizer):

    def __init__(self, params, lr=0.01, lamda=0.1, momentum=0.9, weight_decay=0.0, rho=0.1):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, rho=rho)
        self.lamda = lamda
        super(MyOptimizerTLayerReg, self).__init__(params, defaults)

    def step_hadamard_per_layer(self, global_net=None, thresholds_list=None, outers_list=None, target_layers=None):
        with torch.no_grad():
            group = self.param_groups[0]
            lr = group['lr']
            momentum = group.get('momentum', 0.0)
            weight_decay = group['weight_decay']
            rho = group.get('rho', 5e-06)
            original_shape = [p['original_shape'] for p in outers_list]
            padding_shape = [p['padding_shape'] for p in outers_list]
            com_rate = [p['com_rate'] for p in outers_list]
            seed = [p['seed'] for p in outers_list]
            for layer_id, module in enumerate(target_layers):
                layer_params = [p for p in module.parameters(recurse=False) if p.requires_grad]
                if not layer_params:
                    continue
                orig_n = original_shape[layer_id]
                pad_n = padding_shape[layer_id]
                cr = com_rate[layer_id] if isinstance(com_rate, list) else com_rate
                sd = seed[layer_id] if isinstance(seed, list) else seed
                w_l = torch.cat([p.data.view(-1) for p in layer_params], dim=0)
                outer_product = fast_hadamard_transform(w_l, com_rate=cr, seed=sd)
                v_list = global_net[layer_id]
                t_list = thresholds_list[layer_id]
                T = len(v_list)
                temp_minus = torch.zeros_like(v_list[0])
                for i in range(T):
                    v_i = v_list[i]
                    t_i = t_list[i]
                    clip_vi = clip((outer_product - t_i) / rho)
                    temp_minus_i = clip_vi - v_i
                    temp_minus += temp_minus_i
                grad_outer = fast_hadamard_transform_inverse(temp_minus, original_n=orig_n, padding_shape=pad_n, com_rate=cr, seed=sd)
                grad_outer = grad_outer.view(-1)
                offset = 0
                for p in layer_params:
                    p_numel = p.numel()
                    p_grad_outer = grad_outer[offset:offset + p_numel].view_as(p)
                    offset += p_numel
                    if p.grad is None:
                        continue
                    reg_force = self.lamda / T * p_grad_outer
                    full_grad = p.grad.data + reg_force
                    if weight_decay != 0:
                        full_grad.add_(p.data, alpha=weight_decay)
                    state = self.state[p]
                    if 'momentum_buffer' not in state:
                        buf = state['momentum_buffer'] = torch.clone(full_grad).detach()
                    else:
                        buf = state['momentum_buffer']
                        buf.mul_(momentum).add_(full_grad)
                    p.data.add_(buf, alpha=-lr)

    def zero_grad(self):
        for group in self.param_groups:
            for param in group['params']:
                if param.grad is not None:
                    param.grad.zero_()

def threshold_tiles(thresholds, m):
    width = max(1, THRESHOLD_TILE_ELEMENTS // max(m, 1))
    for start in range(0, thresholds.numel(), width):
        yield thresholds[start:start + width, None]

class FastOptimizer(MyOptimizerTLayerReg):

    @torch.no_grad()
    def step_cached(self, *, thresholds_list, target_layers, operators, projection, consensus_sums):
        group = self.param_groups[0]
        lr, momentum, wd = (group['lr'], group['momentum'], group['weight_decay'])
        for layer_id, module in enumerate(target_layers):
            params = [p for p in module.parameters(recurse=False) if p.requires_grad]
            operator = operators[layer_id]
            thresholds = thresholds_list[layer_id].reshape(-1)
            z = projection(layer_id)
            residual = torch.zeros_like(z)
            for t in threshold_tiles(thresholds, z.numel()):
                difference = z[None, :] - t
                terms = torch.clamp(difference / group['rho'], -1, 1)
                residual.add_(terms.sum(dim=0))
            residual.sub_(consensus_sums[layer_id])
            aligned = operator.transpose(residual)
            offset = 0
            for p in params:
                count = p.numel()
                if p.grad is not None:
                    reg_force = self.lamda / thresholds.numel() * aligned[offset:offset + count].view_as(p)
                    grad = p.grad.data + reg_force
                    if wd:
                        grad.add_(p.data, alpha=wd)
                    self._update_parameter(p, grad, lr, momentum)
                offset += count

    def _update_parameter(self, parameter, grad, lr, momentum):
        state = self.state[parameter]
        if 'momentum_buffer' not in state:
            buffer = state['momentum_buffer'] = grad.clone().detach()
        else:
            buffer = state['momentum_buffer']
            buffer.mul_(momentum).add_(grad)
        parameter.data.add_(buffer, alpha=-lr)

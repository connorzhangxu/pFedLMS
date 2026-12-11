"""Legacy Hadamard operations and cached fast projections."""
import math
import torch

def compute_pad_width(x):
    n = x.shape[-1]
    n_padded = 1 << (n - 1).bit_length()
    return n_padded - n

def pad_tensor(x):
    pad_width = compute_pad_width(x)
    pad_shape = list(x.shape)
    pad_shape[-1] = pad_width
    y = torch.zeros(pad_shape).to(device=x.device)
    x_padded = torch.cat([x, y], dim=-1)
    ori_shape = x.shape[-1]
    return (x_padded, ori_shape)

def fast_hadamard_transform(x, seed=42, com_rate=0.5, return_padding_shape=False):
    x, original_n = pad_tensor(x)
    n = x.shape[-1]
    torch.manual_seed(seed * 2)
    d = torch.randint(0, 2, (n,), device=x.device, dtype=x.dtype) * 2 - 1
    x = x * d
    h = 1
    while h < n:
        x = x.reshape(-1, h * 2).reshape(-1, 2, h).transpose(0, 1).contiguous()
        x = torch.stack((x[0].add(x[1]), x[0].add(-x[1])), dim=1)
        x = x.reshape(-1, h * 2)
        h *= 2
    m = max(int(original_n * com_rate), 1)
    x = x / m ** 0.5
    torch.manual_seed(seed)
    idx = torch.randperm(n)[:m].to(device=x.device)
    x_compressed = x[..., idx]
    if return_padding_shape:
        return (x_compressed, n)
    else:
        return x_compressed

def fast_hadamard_transform_inverse(x_compressed, original_n, padding_shape, seed=42, com_rate=0.5):
    m = max(int(original_n * com_rate), 1)
    torch.manual_seed(seed)
    idx = torch.randperm(padding_shape)[:m].to(device=x_compressed.device)
    if x_compressed.dim() == 1:
        x_full = torch.zeros(padding_shape, device=x_compressed.device)
    else:
        x_full = torch.zeros((x_compressed.shape[0], padding_shape), device=x_compressed.device)
    x_full[..., idx] = x_compressed
    h = 1
    while h < padding_shape:
        x_full = x_full.reshape(-1, h * 2).reshape(-1, 2, h).transpose(0, 1).contiguous()
        x_full = torch.stack((x_full[0] + x_full[1], x_full[0] - x_full[1]), dim=1)
        x_full = x_full.reshape(-1, h * 2)
        h *= 2
    torch.manual_seed(seed * 2)
    d = torch.randint(0, 2, (padding_shape,), device=x_full.device, dtype=x_full.dtype) * 2 - 1
    x_full = x_full * d
    x_full = x_full / padding_shape ** 0.5
    x_full = x_full[..., :original_n]
    return x_full

def butterfly_functional(x):
    """Autograd-compatible reference and pure-tensor compilation boundary."""
    h = 1
    while h < x.numel():
        blocks = x.reshape(-1, 2, h)
        a, b = (blocks[:, 0], blocks[:, 1])
        x = torch.stack((a + b, a - b), dim=1).reshape(-1)
        h *= 2
    return x

def butterfly_tensor(x):
    """Two reusable scratch buffers; no per-stage stack or input mutation."""
    if x.numel() <= 1:
        return x
    if torch.is_grad_enabled() and x.requires_grad:
        return butterfly_functional(x)
    buffers = (torch.empty_like(x), torch.empty_like(x))
    h, stage = (1, 0)
    while h < x.numel():
        source = x.reshape(-1, 2, h)
        output = buffers[stage % 2]
        target = output.reshape(-1, 2, h)
        torch.add(source[:, 0], source[:, 1], out=target[:, 0])
        torch.sub(source[:, 0], source[:, 1], out=target[:, 1])
        x = output
        h *= 2
        stage += 1
    return x

class CachedProjection:
    """Per-round SRHT auxiliaries with legacy RNG and inverse normalization."""

    def __init__(self, n, rate, seed, device, dtype):
        self.n, self.seed = (n, seed)
        self.padded = 1 << (n - 1).bit_length()
        self.m = max(int(n * rate), 1)
        self.device = torch.device(device)
        cpu = torch.Generator(device='cpu').manual_seed(seed)
        self.indices = torch.randperm(self.padded, generator=cpu)[:self.m].to(device)
        self.forward_cpu_rng = cpu.get_state()
        signs = torch.Generator(device=device).manual_seed(seed * 2)
        self.signs = (torch.randint(0, 2, (self.padded,), generator=signs, device=device, dtype=dtype) * 2 - 1).to(torch.int8)
        self.inverse_rng = signs.get_state()

    def restore_forward_rng(self):
        self._seed_cuda(self.seed)
        torch.set_rng_state(self.forward_cpu_rng)

    def restore_inverse_rng(self):
        self._seed_cuda(self.seed * 2)
        if self.device.type == 'cuda':
            torch.random.default_generator.manual_seed(self.seed * 2)
            torch.cuda.set_rng_state(self.inverse_rng, self.device)
        else:
            torch.set_rng_state(self.inverse_rng)

    def _seed_cuda(self, seed):
        if self.device.type not in ('cpu', 'cuda'):
            torch.manual_seed(seed)
        elif torch.cuda.is_initialized():
            for generator in torch.cuda.default_generators:
                generator.manual_seed(seed)
        else:
            torch.cuda.manual_seed_all(seed)

    def butterfly(self, x):
        return butterfly_tensor(x)

    def forward(self, weights, *, restore_rng=True):
        if self.padded != self.n:
            weights = torch.cat((weights, weights.new_zeros(self.padded - self.n)))
        projected = self.butterfly(weights * self.signs)[self.indices] / math.sqrt(self.m)
        if restore_rng:
            self.restore_forward_rng()
        return projected

    def transpose(self, values):
        return self._transpose(values, math.sqrt(self.padded))

    def _transpose(self, values, denominator):
        expanded = values.new_zeros(self.padded)
        expanded[self.indices] = values
        result = self.butterfly(expanded)[:self.n] * self.signs[:self.n] / denominator
        self.restore_inverse_rng()
        return result

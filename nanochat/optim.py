"""
一个高效且简洁的 AdamW/Muon 混合优化器。
通常嵌入层和标量参数走 AdamW，矩阵参数走 Muon。
同一个类同时支持单 GPU 和分布式训练：当没有多 rank 进程组时，
通信操作会被直接跳过，每个 rank（也就是唯一的 rank）拥有全部参数。

改编自：https://github.com/KellerJordan/modded-nanogpt
另有 @karpathy 和 @chrisjmccormick 的贡献。
"""

import torch
import torch.distributed as dist
from torch import Tensor
from nanochat.common import COMPUTE_DTYPE

# -----------------------------------------------------------------------------
"""
经典的 AdamW 优化器，融合内核。
https://arxiv.org/abs/1711.05101
"""

@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(
    p: Tensor,              # (32768, 768) - 参数张量
    grad: Tensor,           # (32768, 768) - 梯度，形状与 p 相同
    exp_avg: Tensor,        # (32768, 768) - 一阶矩，形状与 p 相同
    exp_avg_sq: Tensor,     # (32768, 768) - 二阶矩，形状与 p 相同
    step_t: Tensor,         # () - 0 维 CPU 张量，步数
    lr_t: Tensor,           # () - 0 维 CPU 张量，学习率
    beta1_t: Tensor,        # () - 0 维 CPU 张量，beta1
    beta2_t: Tensor,        # () - 0 维 CPU 张量，beta2
    eps_t: Tensor,          # () - 0 维 CPU 张量，epsilon
    wd_t: Tensor,           # () - 0 维 CPU 张量，权重衰减
) -> None:
    """
    融合 AdamW 步骤：weight_decay -> momentum_update -> bias_correction -> param_update
    全部放在一个编译图里，消除操作之间的 Python 开销。
    0 维 CPU 张量避免超参数变化时重新编译。
    """
    # 一些参数（wte、value_embeds）以 bf16 存储，所以用 fp32 计算，
    # 最后再转回去。MPS 在混合 dtype 操作上报错（CUDA 会自动提升），
    # 而且 1 - beta2 这种标量运算在 bf16 下会丢失全部精度。compile 会把转换融合掉。
    p32 = p.float()
    exp_avg32 = exp_avg.float()
    exp_avg_sq32 = exp_avg_sq.float()
    grad32 = grad.float()
    # 权重衰减（解耦的，在更新之前应用）
    p32.mul_(1 - lr_t * wd_t)
    # 更新滑动平均（lerp_ 更简洁，融合得也好）
    exp_avg32.lerp_(grad32, 1 - beta1_t)
    exp_avg_sq32.lerp_(grad32.square(), 1 - beta2_t)
    # 偏差修正
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    # 计算更新并应用
    denom = (exp_avg_sq32 / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p32.add_(exp_avg32 / denom, alpha=-step_size)
    # 写回去（常见情况下一切都是 fp32，这些是空操作）
    p.copy_(p32)
    exp_avg.copy_(exp_avg32)
    exp_avg_sq.copy_(exp_avg_sq32)

# -----------------------------------------------------------------------------
"""
Muon 优化器，改编自 modded-nanogpt 并做了简化。
https://github.com/KellerJordan/modded-nanogpt

背景：
用 Newton-Schulz 迭代计算 G 的零次幂 / 正交化。我们选择使用一个五次迭代，
其系数经过挑选以最大化在零点处的斜率。为了最小化步数，经验上发现
即使在迭代不再在整个区间上完全收敛到 1 的情况下，继续提高零点处的斜率
也是有效的。因此这个迭代产生的不是 UV^T，而是类似 US'V^T 的东西，
其中 S' 是对角矩阵，S_{ii}' ~ Uniform(0.5, 1.5)。事实证明，相对于
USV^T = G 的 SVD，这对模型性能完全没有损害。

这里使用 Newton-Schulz 迭代的一个潜在收敛性更好的替代方案：
用于正交化的 Polar Express Sign 方法。
https://arxiv.org/pdf/2505.16932
作者：Noah Amsel, David Persson, Christopher Musco, Robert M. Gower。

NorMuon 方差缩减：逐神经元/逐列的自适应学习率，在正交化之后
归一化更新尺度（Muon 的输出在不同神经元上尺度不均匀）。
https://arxiv.org/pdf/2510.05491

还有两个（非常）轻微的可选改进：
1) MuonEq 行均衡：把每一行重新缩放到平均行范数，使进入正交化的谱
   条件更好（https://arxiv.org/abs/2603.28254）
2) Muon+ 重新归一化：把 Frobenius 范数吸附到 sqrt(min(m, n))——
   精确半正交矩阵的范数，用来修正极坐标迭代收敛不足的问题（https://arxiv.org/abs/2602.21545）

nanochat 实现中的一些改动：
- 对参数分组和堆叠采用更简单、更通用的方法
- 用单个融合内核完成 momentum -> polar_express -> variance_reduction -> update 步骤
- 不对模型架构做任何假设（例如注意力权重被融合成 QKVO 格式）
"""

# Polar Express 的系数（针对 num_iters=5、safety_factor=2e-2、cushion=2 计算）
# 来自 https://arxiv.org/pdf/2505.16932
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(
    stacked_grads: Tensor,          # (12, 768, 3072) - 堆叠的梯度
    stacked_params: Tensor,         # (12, 768, 3072) - 堆叠的参数
    momentum_buffer: Tensor,        # (12, 768, 3072) - 一阶矩缓冲
    second_momentum_buffer: Tensor, # (12, 768, 1) 或 (12, 1, 3072) - 因式分解的二阶矩
    momentum_t: Tensor,             # () - 0 维 CPU 张量，动量系数
    lr_t: Tensor,                   # () - 0 维 CPU 张量，学习率
    wd_t: Tensor,                   # () - 0 维 CPU 张量，权重衰减
    beta2_t: Tensor,                # () - 0 维 CPU 张量，二阶矩的 beta2
    ns_steps: int,                  # 5 - Newton-Schulz/Polar Express 迭代次数
    red_dim: int,                   # -1 或 -2 - 方差归约的维度
) -> None:
    """
    融合 Muon 步骤：momentum -> polar_express -> variance_reduction -> cautious_update
    全部放在一个编译图里，消除操作之间的 Python 开销。
    部分常量使用 0 维 CPU 张量，避免值变化时重新编译。
    """

    # Nesterov 动量
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)

    # 可用时转成 bf16 提速；否则跳过转换（fp16 这里不稳定，因为指数范围有限）
    X = g.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else g

    # MuonEq 行均衡：把每一行重新缩放到平均行范数，使进入正交化的谱条件更好
    target = X.float().norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
    row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    X = X * (target / row_norm).to(X.dtype)

    # Polar Express 正交化：把每个更新替换为最近的正交矩阵
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if g.size(-2) > g.size(-1): # 高矩阵（tall）
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else: # 宽矩阵（原始数学形式）
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    # 转回参数 dtype（X 是 bf16 时，下面的混合 dtype 操作在 MPS 上报错）
    g = X.to(stacked_params.dtype)

    # Muon+ 重新归一化：把 Frobenius 范数吸附到 sqrt(min(m, n))
    target_norm = min(g.size(-2), g.size(-1)) ** 0.5
    current_norm = g.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    g = g * (target_norm / current_norm).to(g.dtype)

    # 方差缩减
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)

    # 谨慎的权重衰减 + 参数更新
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)

# -----------------------------------------------------------------------------

class MuonAdamW(torch.optim.Optimizer):
    """
    组合优化器：矩阵参数用 Muon，其他参数用 AdamW。

    AdamW - 融合的 AdamW 优化器步骤。

    Muon - 通过 Newton-Schulz 正交化的动量（MomentUm Orthogonalized by Newton-schulz）
    https://kellerjordan.github.io/posts/muon/

    Muon 内部运行标准的 SGD 动量，然后做正交化后处理：
    把每个二维参数的更新替换为最近的正交矩阵。
    为了高效地正交化每个更新，我们使用 Newton-Schulz 迭代，
    它的优点是可以在 GPU 上以 bfloat16 稳定运行。

    一些警告：
    - Muon 优化器不应用于嵌入层、最终全连接层，或任何 {0,1} 维参数；
      这些都应该用标准方法（例如 AdamW）优化。
    - 对于 4D 卷积滤波器，把它们最后 3 个维度展平即可正常使用。

    同一个类同时覆盖单 GPU 和分布式训练。在分布式场景下
    （初始化了多 rank 进程组），梯度在这里同步
    （nanochat 不使用 DDP），优化器状态跨 rank 分片
    （ZeRO-2 风格）。单 rank 时，所有通信都被跳过，该 rank 拥有全部参数，
    分片代码路径退化为普通的完整张量更新。

    设计目标：
    - 让通信与计算重叠（异步操作）
    - 通过跨 rank 分片优化器状态来最小化内存（ZeRO-2 风格）
    - 尽可能把小张量批量合并成单个通信操作

    通信模式（3 阶段异步）：
    我们使用 3 阶段结构来最大化通信和计算之间的重叠：

        Phase 1: 发起所有异步 reduce 操作
            - 启动所有 reduce_scatter/all_reduce 操作
            - 不等待——让它们在后台运行，我们继续往下走

        Phase 2: 等待 reduce 完成、计算更新、发起 gather
            - 对每个 group：等待它的 reduce，计算更新，发起 gather
            - 按顺序处理 group，前面的 gather 运行的同时后面的计算正在进行

        Phase 3: 等待 gather 完成、拷回
            - 等待所有 gather 完成
            - 把更新后的参数拷回原始张量（仅 Muon）

    AdamW 通信（ZeRO-2 风格）：
    - 小参数（<1024 个元素）：all_reduce 梯度，每个 rank 更新完整参数。
      优化器状态是复制的，但这些参数极小（标量、偏置）。
    - 大参数：reduce_scatter 梯度，每个 rank 得到梯度的 1/N，
      只更新自己那个分片，然后 all_gather 更新后的分片。优化器状态（exp_avg、
      exp_avg_sq）被分片——每个 rank 只保存自己分片的状态。
      要求 param.shape[0] 能被 world_size 整除。

    Muon 通信（堆叠 + 分块）：
    - Muon group 中的所有参数必须形状相同（调用方的责任）。
    - 把所有 K 个参数堆叠成单个 (K, *shape) 张量，以高效通信。
    - 把 K 个参数分给 N 个 rank：每个 rank "拥有" ceil(K/N) 个参数。
    - 对堆叠梯度做 reduce_scatter，每个 rank 得到自己的块。
    - 每个 rank 只对自己拥有的参数计算 Muon 更新。
    - all_gather 把更新后的参数发回所有 rank。
    - 优化器状态（momentum_buffer、second_momentum_buffer）按块分片。
    - 填充：如果 K 不能整除，我们零填充到 (ceil(K/N) * N) 用于通信，
      拷回时忽略填充部分。

    缓冲区复用：
    - 对 Muon，我们为 reduce_scatter 输入分配 stacked_grads，然后把
      同一个缓冲区复用为 all_gather 的输出（stacked_params）。这样省内存，
      因为我们不需要同时持有两个缓冲区。

    参数：
        param_groups: dict 列表，每个 dict 包含：
            - 'params': 参数列表
            - 'kind': 'adamw' 或 'muon'
            - AdamW group：'lr'、'betas'、'eps'、'weight_decay'
            - Muon group：'lr'、'momentum'、'ns_steps'、'beta2'、'weight_decay'
    """
    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
        # 0 维 CPU 张量，避免值变化时 torch.compile 重新编译
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _reduce_adamw(self, group: dict, world_size: int) -> dict:
        """为 AdamW group 发起异步 reduce 操作。返回包含每个参数 info 的 dict。"""
        param_infos = {}
        for p in group['params']:
            grad = p.grad
            if world_size == 1:
                # 单 rank：无通信，原地更新完整参数
                param_infos[p] = dict(future=None, grad_slice=grad, is_small=True)
            elif p.numel() < 1024:
                # 小参数：all_reduce（不需要 scatter/gather）
                future = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                # 大参数：reduce_scatter
                assert grad.shape[0] % world_size == 0, f"AdamW reduce_scatter requires shape[0] ({grad.shape[0]}) divisible by world_size ({world_size})"
                rank_size = grad.shape[0] // world_size
                grad_slice = torch.empty_like(grad[:rank_size])
                future = dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=param_infos)

    def _reduce_muon(self, group: dict, world_size: int) -> dict:
        """为 Muon group 发起异步 reduce 操作。返回 info dict。"""
        params = group['params']
        if world_size == 1:
            # 单 rank：该 rank 拥有所有参数，堆叠的梯度就是"块"
            grad_chunk = torch.stack([p.grad for p in params])
            return dict(future=None, grad_chunk=grad_chunk, stacked_grads=None, chunk_size=len(params))
        chunk_size = (len(params) + world_size - 1) // world_size
        padded_num_params = chunk_size * world_size
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        # 堆叠梯度并零填充到 padded_num_params
        grad_stack = torch.stack([p.grad for p in params])
        stacked_grads = torch.empty(padded_num_params, *shape, dtype=dtype, device=device)
        stacked_grads[:len(params)].copy_(grad_stack)
        if len(params) < padded_num_params:
            stacked_grads[len(params):].zero_()

        # Reduce_scatter 得到这个 rank 的块
        grad_chunk = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        future = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True).get_future()

        return dict(future=future, grad_chunk=grad_chunk, stacked_grads=stacked_grads, chunk_size=chunk_size)

    def _compute_adamw(self, group: dict, info: dict, gather_list: list, rank: int, world_size: int) -> None:
        """等待 reduce，计算 AdamW 更新，为大参数发起 gather。"""
        param_infos = info['param_infos']
        for p in group['params']:
            pinfo = param_infos[p]
            if pinfo['future'] is not None:
                pinfo['future'].wait()
            grad_slice = pinfo['grad_slice']
            state = self.state[p]

            # 小参数操作完整参数；大参数操作分片
            if pinfo['is_small']:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size:(rank + 1) * rank_size]

            # 状态初始化
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p_slice)
                state['exp_avg_sq'] = torch.zeros_like(p_slice)
            state['step'] += 1

            # 填充 0 维张量并运行融合内核
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(
                p_slice, grad_slice, state['exp_avg'], state['exp_avg_sq'],
                self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
            )

            # 大参数需要 all_gather
            if not pinfo['is_small']:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group: dict, info: dict, gather_list: list, rank: int) -> None:
        """等待 reduce，计算 Muon 更新，发起 gather。"""
        if info['future'] is not None:
            info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        grad_chunk = info['grad_chunk']
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        # 这个 rank 拥有多少参数？
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))

        # 获取或创建 group 级状态
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2

        stacked_owned = None
        if num_owned > 0:
            owned_params = [params[start_idx + i] for i in range(num_owned)]
            stacked_owned = torch.stack(owned_params)

            # 填充 0 维张量并运行融合内核
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
            self._muon_wd_t.fill_(group["weight_decay"])
            muon_step_fused(
                grad_chunk[:num_owned], stacked_owned,
                state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                group["ns_steps"], red_dim,
            )

        if info['stacked_grads'] is None:
            # 单 rank：不需要 gather，更新后的堆叠张量直接映射到参数上
            gather_list.append(dict(future=None, stacked_params=stacked_owned, params=params))
            return

        # 构建 all_gather 的输入缓冲
        updated_params = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        if num_owned > 0:
            updated_params[:num_owned].copy_(stacked_owned)
        if num_owned < chunk_size:
            updated_params[num_owned:].zero_()

        # 复用 stacked_grads 缓冲区作为 all_gather 的输出
        stacked_params = info["stacked_grads"]
        future = dist.all_gather_into_tensor(stacked_params, updated_params, async_op=True).get_future()
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params))

    def _finish_gathers(self, gather_list: list) -> None:
        """等待所有 gather 并把 Muon 参数拷回。"""
        for info in gather_list:
            if info["future"] is not None:
                info["future"].wait()
            if info["params"] is not None:
                # Muon：从堆叠缓冲区拷回各个参数
                torch._foreach_copy_(info["params"], list(info["stacked_params"][:len(info["params"])].unbind(0)))

    @torch.no_grad()
    def step(self):
        # 单 rank（没有多 rank 进程组）时跳过所有通信
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1

        # Phase 1: 发起所有异步 reduce 操作
        reduce_infos: list[dict] = []
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group['kind'] == 'muon':
                reduce_infos.append(self._reduce_muon(group, world_size))
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 2: 等待 reduce 完成、计算更新、发起 gather
        gather_list: list[dict] = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group['kind'] == 'adamw':
                self._compute_adamw(group, info, gather_list, rank, world_size)
            elif group['kind'] == 'muon':
                self._compute_muon(group, info, gather_list, rank)
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 3: 等待 gather 完成、拷回
        self._finish_gathers(gather_list)

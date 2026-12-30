"""
GPT 模型（重写版，简单很多）
显著特性：
- 旋转位置编码（没有位置嵌入）
- QK 归一化
- token 嵌入与 lm_head 权重不共享
- MLP 中使用 relu^2 激活
- token 嵌入后做归一化
- rmsnorm 中无可学习参数
- 线性层无 bias
- 支持 Group-Query Attention (GQA) 以实现更高效的推理
- Flash Attention 3 集成
- 支持 nanochat-loop v2：物理/逻辑循环调度、VE 模式、Read 门控、BOSSmearFix、
  零拷贝 GQA XSA、Per-Loop Norm/LoRA、Delayed Recurrence 及 FlexAttention 文档隔离掩码
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import get_dist_info, print0, COMPUTE_DTYPE
from nanochat.optim import MuonAdamW

# 我们自定义的 Flash Attention 模块：兼容时自动使用 FA3，否则回退到 SDPA
from nanochat.flash_attention import flash_attn

try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    HAS_FLEX_ATTENTION = True
except ImportError:
    flex_attention = None
    create_block_mask = None
    HAS_FLEX_ATTENTION = False

_COMPILED_FLEX_ATTN_CUDA = None


def _get_flex_attention(is_cuda: bool):
    """Return compiled flex_attention when called eagerly on CUDA, else flex_attention."""
    global _COMPILED_FLEX_ATTN_CUDA
    if is_cuda and not torch.compiler.is_compiling() and not torch._dynamo.config.disable:
        if _COMPILED_FLEX_ATTN_CUDA is None:
            _COMPILED_FLEX_ATTN_CUDA = torch.compile(flex_attention)
        return _COMPILED_FLEX_ATTN_CUDA
    return flex_attention


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6 # 查询头数量
    n_kv_head: int = 6 # 键/值头数量（GQA）
    n_embd: int = 768
    # 滑动窗口注意力模式字符串，按层平铺。最后一层始终是 L。
    # 字符：L=长（完整上下文），S=短（四分之一上下文）
    # 示例："L"=全部完整上下文，"SL"=交替，"SSL"=两个短后一个长
    window_pattern: str = "SSSL"
    # nanochat-loop v2 扩展配置（默认值保持与 master 完全向后兼容）
    loop_start: int = -1
    loop_len: int = 0
    loop_reps: int = 1
    ve_mode: str = "shared"          # "shared" | "none_pass2" | "untied_gate" | "untied_all"
    backout_mode: str = "default"    # "default" | "off" | "pass1_end"
    bos_smear_fix: bool = False
    bos_token_id: int = -1
    read_mode: str = "none"          # "none" | "static" | "convex" | "conditioned"
    read_rank: int = 16
    xsa_layers: str = ""             # 逗号分隔的 0-indexed 逻辑层 ID
    loop_norm_gains: bool = False
    loop_lora_rank: int = 0
    use_flex_doc_mask: bool = False
    delayed_loop: bool = False


def norm(x):
    return F.rms_norm(x, (x.size(-1),)) # 注意：这会在 bf16 下运行，看起来没问题


class Linear(nn.Linear):
    """nn.Linear，在前向传播时把权重转成与输入相同的 dtype。
    替代 autocast：主权重保持 fp32 以保证优化器精度，
    但矩阵乘法以激活的 dtype 运行（通常来自嵌入层的 bf16）。"""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def has_ve(layer_idx, n_layer):
    """如果 GPT 层应该具有 Value Embedding（交替出现，最后一层始终包含）则返回 True。"""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    # 注意：这里旋转的是 -theta，与教科书惯例互为转置。功能上
    # 等价（只有相对 q/k 旋转才重要），保留是为了检查点兼容。
    assert x.ndim == 4  # 多头注意力
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # 把最后一维分成两半
    y1 = x1 * cos + x2 * sin # 成对旋转维度
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


def _parse_xsa_layers(spec: str, n_layer: int) -> set[int]:
    """Parse comma-separated logical layer IDs for XSA projection."""
    if not spec or not spec.strip():
        return set()
    layers = set()
    for token in spec.split(","):
        tok = token.strip()
        if not tok:
            continue
        lid = int(tok)
        if not (0 <= lid < n_layer):
            raise ValueError(f"xsa_layers entry {lid} out of range [0, {n_layer})")
        layers.add(lid)
    return layers


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx, n_layers=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0 #n_embd能整除头数
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 12
        ve_n_layers = config.n_layer if n_layers is None else n_layers
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, ve_n_layers) else None

    def forward(
        self,
        x,
        ve,
        cos_sin,
        window_size,
        kv_cache,
        logical_layer_idx=None,
        ve_gate_override=None,
        apply_xsa=False,
        block_mask=None,
        is_last_kv_layer=None,
    ):
        B, T, C = x.size()

        # 把输入投影得到查询、键和值
        # 形状：(B, T, H, D) - FA3 的原生布局，无需转置！
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # 值残差（ResFormer）：按头用输入相关的门把值嵌入混合进来
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate_mod = self.ve_gate if ve_gate_override is None else ve_gate_override
            gate = 3 * torch.sigmoid(gate_mod(x[..., :self.ve_gate_channels]))  # (B, T, n_kv_head)，范围 (0, 3)
            v = v + gate.unsqueeze(-1) * ve

        # 给查询和键应用旋转嵌入，得到相对位置编码
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k) # QK 归一化
        q = q * 1.2  # 更锐利的注意力（把缩放因子分摊到 Q 和 K），TODO 再想想更好的方案
        k = k * 1.2

        # 注意力计算：FlexAttention 文档掩码 / FA3 / SDPA / KV cache
        if kv_cache is None:
            if block_mask is not None:
                enable_gqa = self.n_head != self.n_kv_head
                if isinstance(block_mask, torch.Tensor):
                    y = F.scaled_dot_product_attention(
                        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                        attn_mask=block_mask, enable_gqa=enable_gqa,
                    ).transpose(1, 2)
                else:
                    flex_fn = _get_flex_attention(q.is_cuda)
                    y = flex_fn(
                        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                        block_mask=block_mask, enable_gqa=enable_gqa,
                    ).transpose(1, 2)
            else:
                # 训练：因果注意力，可选滑动窗口
                y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        else:
            # 推理：使用 flash_attn_with_kvcache，它负责缓存管理
            cache_layer_idx = self.layer_idx if logical_layer_idx is None else logical_layer_idx
            k_cache, v_cache = kv_cache.get_layer_cache(cache_layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
            )
            # 最后一层处理完后推进位置
            advance_cache = (cache_layer_idx == kv_cache.n_layers - 1) if is_last_kv_layer is None else is_last_kv_layer
            if advance_cache:
                kv_cache.advance(T)

        # 重新组装注意力头并投影回残差流（可选零拷贝 GQA XSA 投影）
        y = y.contiguous()
        if apply_xsa:
            g = self.n_head // self.n_kv_head
            vn = F.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(3)  # (B, T, n_kv_head, 1, D)
            y_g = y.float().view(B, T, self.n_kv_head, g, self.head_dim)
            y_g = y_g - (y_g * vn).sum(dim=-1, keepdim=True) * vn
            y = y_g.to(x.dtype).view(B, T, -1)
        else:
            y = y.view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx, n_layers=None):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx, n_layers=n_layers)
        self.mlp = MLP(config)

    def forward(
        self,
        x,
        ve,
        cos_sin,
        window_size,
        kv_cache,
        logical_layer_idx=None,
        ve_gate_override=None,
        apply_xsa=False,
        attn_norm_gain=None,
        mlp_norm_gain=None,
        mlp_lora=None,
        pass2_alpha=None,
        block_mask=None,
        is_last_kv_layer=None,
    ):
        x_attn_in = norm(x)
        if attn_norm_gain is not None:
            x_attn_in = x_attn_in * attn_norm_gain.to(x.dtype)
        attn_out = self.attn(
            x_attn_in, ve, cos_sin, window_size, kv_cache,
            logical_layer_idx=logical_layer_idx,
            ve_gate_override=ve_gate_override,
            apply_xsa=apply_xsa,
            block_mask=block_mask,
            is_last_kv_layer=is_last_kv_layer,
        )
        x = x + (pass2_alpha * attn_out if pass2_alpha is not None else attn_out)

        x_mlp_in = norm(x)
        if mlp_norm_gain is not None:
            x_mlp_in = x_mlp_in * mlp_norm_gain.to(x.dtype)
        mlp_out = self.mlp(x_mlp_in)
        if mlp_lora is not None:
            lora_a, lora_b = mlp_lora
            lora_scale = lora_a.size(1) ** -0.5
            mlp_out = mlp_out + ((x_mlp_in @ lora_a.to(x.dtype)) @ lora_b.to(x.dtype)) * lora_scale
        x = x + (pass2_alpha * mlp_out if pass2_alpha is not None else mlp_out)
        return x


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        """
        注意一个大坑：这个 __init__ 函数运行在 meta device 上下文中（！！）
        因此，这里面的任何计算都只有形状和 dtype，没有实际数据。
        => 我们实际上是在 init_weights() 里初始化所有数据（参数、缓冲区等）。
        param : pad_vocab_size_to 将词表大小（vocab_size）向上对齐（填充）为 64 的整数倍。
        """
        super().__init__()
        self.config = config
        assert config.ve_mode in ("shared", "none_pass2", "untied_gate", "untied_all"), f"Invalid ve_mode: {config.ve_mode}"
        assert config.backout_mode in ("default", "off", "pass1_end"), f"Invalid backout_mode: {config.backout_mode}"
        assert config.read_mode in ("none", "static", "convex", "conditioned"), f"Invalid read_mode: {config.read_mode}"
        assert config.loop_reps >= 1, f"loop_reps must be >= 1, got {config.loop_reps}"

        self.is_looped = config.loop_reps > 1 and config.loop_len > 0 and config.loop_start >= 0
        if self.is_looped:
            assert config.loop_start + config.loop_len * config.loop_reps <= config.n_layer, (
                f"Loop range [{config.loop_start}, {config.loop_start + config.loop_len * config.loop_reps}) "
                f"exceeds n_layer={config.n_layer}"
            )
            self.n_phys = config.n_layer - config.loop_len * (config.loop_reps - 1)
        else:
            self.n_phys = config.n_layer

        if config.backout_mode == "pass1_end":
            assert self.is_looped, "backout_mode='pass1_end' requires an active loop configuration"
        if config.read_mode != "none":
            assert self.is_looped and config.loop_start >= 1 and config.loop_len >= 2, (
                "read_mode != 'none' requires looped config with loop_start >= 1 and loop_len >= 2"
            )
        if config.delayed_loop:
            assert self.is_looped, "delayed_loop=True requires an active loop configuration"

        self.schedule = self._build_schedule(config)
        for logical_i, phys_i, pass_idx in self.schedule:
            if config.ve_mode == "none_pass2" and pass_idx >= 1:
                continue
            assert has_ve(logical_i, config.n_layer) == has_ve(phys_i, self.n_phys), (
                f"VE parity mismatch at logical={logical_i}, phys={phys_i}, pass={pass_idx} "
                f"(n_layer={config.n_layer}, n_phys={self.n_phys})"
            )

        self.xsa_layers = _parse_xsa_layers(config.xsa_layers, config.n_layer)
        self.delayed_loop = config.delayed_loop
        self.loop_active = not config.delayed_loop
        self._warned_no_flex = False

        # 为滑动窗口注意力计算每层的窗口大小（按逻辑层索引）
        # window_size 是 (left, right) 元组：(-1, 0) 表示完整上下文，(N, 0) 表示滑动窗口
        self.window_sizes = self._compute_window_sizes(config)
        # 为了效率填充词表（DDP、张量核心）。这只是优化——输出在 forward() 中被裁剪。
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, phys_i, n_layers=self.n_phys) for phys_i in range(self.n_phys)]),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        # 每层可学习的标量（灵感来自 modded-nanogpt），按逻辑层索引
        # resid_lambdas：缩放每层的残差流（初始 1.0 = 中性）
        # x0_lambdas：把初始嵌入逐层混合回来（初始 0.0 = 禁用）
        # 分开成独立参数，以便它们可以有不同的优化器处理
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))   # 假初始化，真正的初始化在 init_weights()
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))     # 假初始化，真正的初始化在 init_weights()
        # Smear：把前一个 token 的嵌入混进当前 token（廉价的类 bigram 信息）
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        # Backout：在最终归一化前减去缓存的中间层残差，以去除低级特征
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        if config.backout_mode == "off":
            self.backout_lambda.requires_grad_(False)

        # Value embeddings（ResFormer 风格）：交替层，最后一层始终包含
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        if config.ve_mode == "untied_all":
            self.value_embeds = nn.ModuleDict({
                str(i): nn.Embedding(padded_vocab_size, kv_dim)
                for i in range(config.n_layer) if has_ve(i, config.n_layer)
            })
        else:
            self.value_embeds = nn.ModuleDict({
                str(i): nn.Embedding(padded_vocab_size, kv_dim)
                for i in range(self.n_phys) if has_ve(i, self.n_phys)
            })

        # 可选 Pass 2+ 非共享 ve_gate
        self.loop_ve_gates = nn.ModuleDict()
        if config.ve_mode in ("untied_gate", "untied_all"):
            ve_gate_channels = 12
            for logical_i, phys_i, pass_idx in self.schedule:
                if pass_idx >= 1 and has_ve(logical_i, config.n_layer):
                    self.loop_ve_gates[str(logical_i)] = Linear(ve_gate_channels, config.n_kv_head, bias=False)

        # 固定边界 Read 门控（Pass 2 入口）
        self.read_mode = config.read_mode
        if self.read_mode != "none":
            self.read_tap_layers = (
                config.loop_start - 1,
                config.loop_start + config.loop_len // 2 - 1,
                config.loop_start + config.loop_len - 1,
            )
            self.read_entry_layer = config.loop_start + config.loop_len
            self.read_bias = nn.Parameter(torch.zeros(3))
        else:
            self.read_tap_layers = None
            self.read_entry_layer = -1
            self.read_bias = None
        self.read_q = nn.Parameter(torch.zeros(config.n_embd)) if self.read_mode == "convex" else None
        if self.read_mode == "conditioned":
            self.read_w_a = nn.Parameter(torch.empty(config.n_embd, config.read_rank))
            self.read_w_b = nn.Parameter(torch.zeros(config.read_rank, config.n_embd))
        else:
            self.read_w_a = None
            self.read_w_b = None

        # Per-loop 归一化增益（按逻辑层）
        if config.loop_norm_gains:
            self.loop_norm_attn = nn.ParameterList([nn.Parameter(torch.ones(config.n_embd)) for _ in range(config.n_layer)])
            self.loop_norm_mlp = nn.ParameterList([nn.Parameter(torch.ones(config.n_embd)) for _ in range(config.n_layer)])
        else:
            self.loop_norm_attn = None
            self.loop_norm_mlp = None

        # Per-loop MLP LoRA 适配器（按 pass_idx >= 1 和 phys_i 索引）
        if config.loop_lora_rank > 0 and self.is_looped:
            self.loop_lora_a = nn.ParameterDict()
            self.loop_lora_b = nn.ParameterDict()
            for _, phys_i, pass_idx in self.schedule:
                if pass_idx >= 1:
                    key = f"{pass_idx}_{phys_i}"
                    if key not in self.loop_lora_a:
                        self.loop_lora_a[key] = nn.Parameter(torch.empty(config.n_embd, config.loop_lora_rank))
                        self.loop_lora_b[key] = nn.Parameter(torch.zeros(config.loop_lora_rank, config.n_embd))
        else:
            self.loop_lora_a = None
            self.loop_lora_b = None

        # Delayed Recurrence 的 Pass 2 渐进开关标量
        self.pass2_alpha = nn.Parameter(torch.zeros(1)) if config.delayed_loop else None

        # 为了支持 meta device 初始化，我们在这里初始化旋转嵌入，但它们只是"假的" meta 张量。
        # 至于 rotary_seq_len，这些旋转嵌入内存很小/便宜，
        # 所以让我们超额计算 10 倍，但如果真的达到那个量级就断言失败。
        # 未来可以动态扩展缓存，现在这样就行。
        self.rotary_seq_len = config.sequence_len * 10 # 超额计算 10 倍应该够了，TODO 做得更好？
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False) # persistent=False 表示不会保存到检查点
        self.register_buffer("sin", sin, persistent=False)

    def _build_schedule(self, config) -> list[tuple[int, int, int]]:
        """Build explicit execution schedule [(logical_i, phys_i, pass_idx), ...]."""
        if not self.is_looped:
            return [(i, i, 0) for i in range(config.n_layer)]
        schedule = []
        for i in range(config.loop_start):
            schedule.append((i, i, 0))
        for pass_idx in range(config.loop_reps):
            for k in range(config.loop_len):
                logical_i = config.loop_start + pass_idx * config.loop_len + k
                phys_i = config.loop_start + k
                schedule.append((logical_i, phys_i, pass_idx))
        coda_start = config.loop_start + config.loop_reps * config.loop_len
        offset = config.loop_len * (config.loop_reps - 1)
        for logical_i in range(coda_start, config.n_layer):
            schedule.append((logical_i, logical_i - offset, 0))
        return schedule

    def _active_schedule(self, loop_reps_override=None) -> list[tuple[int, int, int]]:
        """Return active execution schedule honoring delayed_loop and optional loop_reps_override."""
        if loop_reps_override is None:
            if self.loop_active:
                return self.schedule
            return [step for step in self.schedule if step[2] == 0]

        assert loop_reps_override >= 1, f"loop_reps_override must be >= 1, got {loop_reps_override}"
        if not self.is_looped:
            return self.schedule

        cfg = self.config
        schedule = []
        for i in range(cfg.loop_start):
            schedule.append((i, i, 0))
        for p in range(loop_reps_override):
            ref_p = min(p, cfg.loop_reps - 1)
            for k in range(cfg.loop_len):
                ref_logical_i = cfg.loop_start + ref_p * cfg.loop_len + k
                phys_i = cfg.loop_start + k
                schedule.append((ref_logical_i, phys_i, p))
        coda_start = cfg.loop_start + cfg.loop_reps * cfg.loop_len
        offset = cfg.loop_len * (cfg.loop_reps - 1)
        for logical_i in range(coda_start, cfg.n_layer):
            schedule.append((logical_i, logical_i - offset, 0))
        return schedule

    def set_loop_active(self, active: bool):
        """Toggle delayed loop execution (Phase 1 -> Phase 2)."""
        self.loop_active = bool(active)

    @torch.no_grad()
    def init_weights(self):
        """
        在这样一个函数里初始化整个模型，以求最大清晰度。

        wte (嵌入):     normal, std=0.8
        lm_head:             normal, std=0.001
        每个 block：
            attn.c_q:        uniform, std=1/sqrt(n_embd)
            attn.c_k:        uniform, std=1/sqrt(n_embd)
            attn.c_v:        uniform, std=1/sqrt(n_embd)
            attn.c_proj:     zeros
            mlp.c_fc:        uniform, std=0.4/sqrt(n_embd)
            mlp.c_proj:      zeros
        """

        # 嵌入和解嵌入
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks：均匀初始化，边界 = sqrt(3) * std（与 normal 的标准差相同）
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) 乘数保证 Uniform 达到与 Normal 相同的标准差
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s) # 权重用 Uniform 以避免离群值
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight) # 投影初始化为零
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)  # c_fc 用 0.4 倍初始化尺度
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        # 每层标量
        # 每层 resid 初始化：浅层残差更强，深层更弱
        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
        # 衰减的 x0 初始化：浅层获得更多输入嵌入混合
        for i in range(n_layer):
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

        # Smear/backout 标量和 smear gate 必须显式初始化
        torch.nn.init.zeros_(self.smear_lambda)
        if self.config.backout_mode == "off":
            torch.nn.init.zeros_(self.backout_lambda)
        else:
            torch.nn.init.constant_(self.backout_lambda, 0.2)
        torch.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

        # Value embeddings（像 c_v 一样初始化：相同 std 的 uniform）
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)

        # Gate 权重用小正值初始化，让 gate 从略高于中性的位置开始
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)
        for gate in self.loop_ve_gates.values():
            torch.nn.init.uniform_(gate.weight, 0.0, 0.02)

        # Read 门控初始化：b=[-6,-6,0], q=0, w_a=Uniform(±1/sqrt(n_embd)), w_b=0
        lowrank_bound = 1.0 / math.sqrt(n_embd)
        if self.read_bias is not None:
            self.read_bias.data.copy_(torch.tensor([-6.0, -6.0, 0.0], dtype=self.read_bias.dtype, device=self.read_bias.device))
        if self.read_q is not None:
            torch.nn.init.zeros_(self.read_q)
        if self.read_w_a is not None:
            torch.nn.init.uniform_(self.read_w_a, -lowrank_bound, lowrank_bound)
        if self.read_w_b is not None:
            torch.nn.init.zeros_(self.read_w_b)

        # Per-loop norm gains 初始化为 1.0
        if self.loop_norm_attn is not None:
            for p in self.loop_norm_attn:
                torch.nn.init.ones_(p)
            for p in self.loop_norm_mlp:
                torch.nn.init.ones_(p)

        # Per-loop LoRA 初始化：A=Uniform(±1/sqrt(n_embd)), B=0（修正转置 fan_in=n_embd）
        if self.loop_lora_a is not None:
            for p in self.loop_lora_a.values():
                torch.nn.init.uniform_(p, -lowrank_bound, lowrank_bound)
            for p in self.loop_lora_b.values():
                torch.nn.init.zeros_(p)

        # Delayed loop pass2_alpha 初始化为 0
        if self.pass2_alpha is not None:
            torch.nn.init.zeros_(self.pass2_alpha)

        # 旋转嵌入
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

        # 把嵌入转成 COMPUTE_DTYPE：优化器可以容忍降低精度的嵌入，
        # 而且能省内存。例外：fp16 需要 fp32 嵌入，
        # 因为 GradScaler 无法对 fp16 梯度做 unscale。
        if COMPUTE_DTYPE != torch.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=100000, device=None):
        # TODO：把 base theta 调大？例如 100K 最近更常用
        # 从模型嵌入自动检测设备
        if device is None:
            device = self.transformer.wte.weight.device
        # 按通道步进
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        # 按时间步进
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # 计算每个 (time, channel) 组合的旋转频率
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(COMPUTE_DTYPE), sin.to(COMPUTE_DTYPE)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # 加上 batch 和 head 维度，便于后面广播
        return cos, sin

    def _compute_window_sizes(self, config):
        """
        为滑动窗口注意力计算每层的窗口大小。

        返回 (left, right) 元组列表，对应 FA3 的 window_size 参数：
        - left: 当前位置之前可以关注的 token 数（-1 = 不限）
        - right: 当前位置之后可以关注的 token 数（因果为 0）

        模式字符串按层平铺。最后一层始终是 L（完整上下文）。
        字符：L=长（完整上下文），S=短（四分之一上下文）
        """
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
        # 把字符映射到窗口大小
        long_window = config.sequence_len
        short_window = -(-long_window // 4 // 128) * 128  # 向上取整到 FA3 的 tile 大小（2048 -> 768）
        char_to_window = {
            "L": (long_window, 0),
            "S": (short_window, 0),
        }
        # 按逻辑层平铺模式
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        # 最后一层始终使用完整上下文
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def _step_has_ve(self, logical_i: int, phys_i: int, pass_idx: int) -> bool:
        if self.config.ve_mode == "none_pass2" and pass_idx >= 1:
            return False
        if self.config.ve_mode == "untied_all":
            return str(logical_i) in self.value_embeds
        return str(phys_i) in self.value_embeds

    def _active_matmul_params(self) -> int:
        """Count matrix-multiply parameters executed per token in the active schedule."""
        total = self.lm_head.weight.numel() + self.smear_gate.weight.numel()
        active_sched = self._active_schedule()
        for logical_i, phys_i, pass_idx in active_sched:
            block = self.transformer.h[phys_i]
            # Core block linears (c_q, c_k, c_v, c_proj, c_fc, c_proj)
            total += (
                block.attn.c_q.weight.numel()
                + block.attn.c_k.weight.numel()
                + block.attn.c_v.weight.numel()
                + block.attn.c_proj.weight.numel()
                + block.mlp.c_fc.weight.numel()
                + block.mlp.c_proj.weight.numel()
            )
            if self._step_has_ve(logical_i, phys_i, pass_idx):
                total += 12 * self.config.n_kv_head
            if self.loop_lora_a is not None and pass_idx >= 1:
                lora_key = f"{min(pass_idx, self.config.loop_reps - 1)}_{phys_i}"
                total += self.loop_lora_a[lora_key].numel() + self.loop_lora_b[lora_key].numel()
        if self.read_w_a is not None and self.loop_active:
            total += self.read_w_a.numel() + self.read_w_b.numel()
        return total

    def estimate_flops(self):
        """
        返回模型每个 token 的估算 FLOPs（前向 + 反向），按当前活跃逻辑深度计算。
        """
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        attn_flops = 0
        for logical_i, _, _ in self._active_schedule():
            window = self.window_sizes[logical_i][0]
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        num_flops_per_token = 6 * self._active_matmul_params() + attn_flops
        return num_flops_per_token

    def num_matmul_params(self):
        """
        参与 token 流矩阵乘法的唯一物理参数数量（按模块结构计数）。
        """
        matmul_params = sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))
        return matmul_params

    def estimate_decode_flops(self, context_len):
        """推理时在给定上下文长度下解码一个 token 的前向 FLOPs。"""
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = sum(
            4 * h * q * min(context_len, self.window_sizes[logical_i][0])
            for logical_i, _, _ in self._active_schedule()
        )
        return 2 * self._active_matmul_params() + attn_flops

    def estimate_prefill_flops(self, num_tokens):
        """prefill 一个 prompt 的前向 FLOPs。"""
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = 0
        for logical_i, _, _ in self._active_schedule():
            window = self.window_sizes[logical_i][0]
            w = min(window, num_tokens)
            attended_tokens = w * (w + 1) // 2 + (num_tokens - w) * w
            attn_flops += 4 * h * q * attended_tokens
        return 2 * self._active_matmul_params() * num_tokens + attn_flops

    def kv_bytes_per_token(self):
        """推理时每行（所有活跃逻辑层）存储一个 token 的 KV cache 所需的字节数。"""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize
        return len(self._active_schedule()) * 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes

    def kv_read_bytes(self, context_len):
        """给定上下文长度下，一步解码读取的 KV cache 字节数，按行计算。"""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize
        total = 0
        for logical_i, _, _ in self._active_schedule():
            window = self.window_sizes[logical_i][0]
            total += 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes * min(context_len, window)
        return total

    def num_scaling_params(self):
        """为扩展定律分析返回详细的参数计数。"""
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = (
            self.resid_lambdas.numel()
            + self.x0_lambdas.numel()
            + self.smear_gate.weight.numel()
            + self.smear_lambda.numel()
            + self.backout_lambda.numel()
        )
        loop_params = sum(p.numel() for p in self.loop_ve_gates.parameters())
        for p in (self.read_bias, self.read_q, self.read_w_a, self.read_w_b, self.pass2_alpha):
            if p is not None:
                loop_params += p.numel()
        if self.loop_norm_attn is not None:
            loop_params += sum(p.numel() for p in self.loop_norm_attn) + sum(p.numel() for p in self.loop_norm_mlp)
        if self.loop_lora_a is not None:
            loop_params += sum(p.numel() for p in self.loop_lora_a.values()) + sum(p.numel() for p in self.loop_lora_b.values())

        total = wte + value_embeds + lm_head + transformer_matrices + scalars + loop_params
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        out = {
            'wte': wte,
            'value_embeds': value_embeds,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': total,
        }
        if loop_params > 0:
            out['loop_params'] = loop_params
        return out

    def setup_optimizer(
        self,
        unembedding_lr=0.004,
        embedding_lr=0.2,
        matrix_lr=0.02,
        weight_decay=0.0,
        scalar_lr=0.5,
        read_lr=None,
        lora_lr=None,
    ):
        model_dim = self.config.n_embd

        # 把所有可训练参数分成不同的组（用 dict.fromkeys 去重共享 Block 参数）
        matrix_params = list(dict.fromkeys(p for p in self.transformer.h.parameters() if p.requires_grad))
        value_embeds_params = [p for p in self.value_embeds.parameters() if p.requires_grad]
        embedding_params = [p for p in self.transformer.wte.parameters() if p.requires_grad]
        lm_head_params = [p for p in self.lm_head.parameters() if p.requires_grad]
        resid_params = [self.resid_lambdas] if self.resid_lambdas.requires_grad else []
        x0_params = [self.x0_lambdas] if self.x0_lambdas.requires_grad else []
        smear_params = [self.smear_gate.weight, self.smear_lambda]
        if self.backout_lambda.requires_grad:
            smear_params.append(self.backout_lambda)

        read_q_params = [self.read_q] if (self.read_q is not None and self.read_q.requires_grad) else []
        read_lowrank_params = [p for p in (self.read_w_a, self.read_w_b) if p is not None and p.requires_grad]
        read_bias_params = [self.read_bias] if (self.read_bias is not None and self.read_bias.requires_grad) else []
        loop_norm_params = []
        if self.loop_norm_attn is not None:
            loop_norm_params.extend(p for p in self.loop_norm_attn if p.requires_grad)
            loop_norm_params.extend(p for p in self.loop_norm_mlp if p.requires_grad)
        loop_lora_params = []
        if self.loop_lora_a is not None:
            loop_lora_params.extend(p for p in self.loop_lora_a.values() if p.requires_grad)
            loop_lora_params.extend(p for p in self.loop_lora_b.values() if p.requires_grad)
        pass2_alpha_params = [self.pass2_alpha] if (self.pass2_alpha is not None and self.pass2_alpha.requires_grad) else []
        untied_ve_gate_params = [p for p in self.loop_ve_gates.parameters() if p.requires_grad]

        all_grouped = (
            matrix_params + value_embeds_params + embedding_params + lm_head_params
            + resid_params + x0_params + smear_params
            + read_q_params + read_lowrank_params + read_bias_params + loop_norm_params
            + loop_lora_params + pass2_alpha_params + untied_ve_gate_params
        )
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        assert len({id(p) for p in all_grouped}) == len(all_grouped), "Duplicate parameters in optimizer groups"
        assert len(all_grouped) == len(trainable_params), (
            f"Optimizer parameter count mismatch: grouped={len(all_grouped)} vs trainable={len(trainable_params)}"
        )

        # 为 AdamW 参数按 ∝1/√dmodel 缩放学习率（针对 768 维模型调优）
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        # 构建 param_groups，显式写出所有必需字段
        param_groups = [
            # AdamW groups（嵌入、lm_head、标量）
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale * 0.5, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),  # x0 用更高的 beta1
            dict(kind='adamw', params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]

        # Loop / Read 专属 AdamW groups（仅非空时添加，保持默认模型及 Read_v1 convex 完全向后兼容）
        effective_read_lr = (read_lr if read_lr is not None else scalar_lr * 0.05) * dmodel_lr_scale
        effective_read_lowrank_lr = (read_lr if read_lr is not None else unembedding_lr * 0.25) * dmodel_lr_scale
        effective_read_bias_lr = (read_lr if read_lr is not None else scalar_lr * 0.1) * dmodel_lr_scale
        effective_lora_lr = (lora_lr if lora_lr is not None else unembedding_lr * 0.25) * dmodel_lr_scale
        if read_q_params:
            param_groups.append(dict(kind='adamw', params=read_q_params, lr=effective_read_lr, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.01))
        if read_lowrank_params:
            param_groups.append(dict(kind='adamw', params=read_lowrank_params, lr=effective_read_lowrank_lr, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.01))
        if read_bias_params:
            param_groups.append(dict(kind='adamw', params=read_bias_params, lr=effective_read_bias_lr, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0))
        if loop_norm_params:
            param_groups.append(dict(kind='adamw', params=loop_norm_params, lr=scalar_lr * 0.005 * dmodel_lr_scale, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0))
        if loop_lora_params:
            param_groups.append(dict(kind='adamw', params=loop_lora_params, lr=effective_lora_lr, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.01))
        if pass2_alpha_params:
            param_groups.append(dict(kind='adamw', params=pass2_alpha_params, lr=scalar_lr * 0.1 * dmodel_lr_scale, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0))
        if untied_ve_gate_params:
            param_groups.append(dict(kind='adamw', params=untied_ve_gate_params, lr=matrix_lr * dmodel_lr_scale, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0))

        # Muon groups（矩阵参数，按形状分组以便堆叠）
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay,
            ))

        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def _embed_and_smear(self, idx, kv_cache=None):
        """Embed tokens and apply bigram smear (with optional BOSSmearFix)."""
        B, T = idx.size()
        x = self.transformer.wte(idx)
        x = x.to(COMPUTE_DTYPE)
        x = norm(x)

        fix_bos = self.config.bos_smear_fix and self.config.bos_token_id >= 0
        if kv_cache is None:
            assert T > 1, "Training forward pass should have T > 1"
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            if fix_bos:
                not_bos = (idx[:, 1:] != self.config.bos_token_id).unsqueeze(-1).to(x.dtype)
                gate = gate * not_bos
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            x_pre_smear = kv_cache.prev_embedding
            kv_cache.prev_embedding = x[:, -1:, :]
            if T > 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                if fix_bos:
                    not_bos = (idx[:, 1:] != self.config.bos_token_id).unsqueeze(-1).to(x.dtype)
                    gate = gate * not_bos
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
            elif x_pre_smear is not None:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
                if fix_bos:
                    not_bos = (idx != self.config.bos_token_id).unsqueeze(-1).to(x.dtype)
                    gate = gate * not_bos
                x = x + gate * x_pre_smear
        return x

    @torch.compiler.disable
    def _build_doc_masks(self, idx, active_schedule):
        """Build per-window document-isolated causal masks when use_flex_doc_mask=True."""
        if not (self.config.use_flex_doc_mask and self.config.bos_token_id >= 0):
            return {}
        B, T = idx.size()
        doc_id = (idx == self.config.bos_token_id).cumsum(dim=1)
        unique_windows = {self.window_sizes[logical_i][0] for logical_i, _, _ in active_schedule}
        masks = {}

        if HAS_FLEX_ATTENTION:
            for window in unique_windows:
                def make_mask_mod(win=window):
                    def mask_mod(b, h, q_idx, kv_idx):
                        q_safe = q_idx.clamp(max=T - 1)
                        kv_safe = kv_idx.clamp(max=T - 1)
                        ok = (
                            (q_idx >= kv_idx)
                            & (q_idx < T)
                            & (kv_idx < T)
                            & (doc_id[b, q_safe] == doc_id[b, kv_safe])
                        )
                        if win >= 0 and win < T:
                            ok = ok & ((q_idx - kv_idx) <= win)
                        return ok
                    return mask_mod

                masks[window] = create_block_mask(
                    make_mask_mod(), B=B, H=None, Q_LEN=T, KV_LEN=T,
                    device=idx.device, _compile=False,
                )
        else:
            if not self._warned_no_flex:
                print0("WARNING: torch.nn.attention.flex_attention unavailable; falling back to dense SDPA doc mask.")
                self._warned_no_flex = True
            pos = torch.arange(T, device=idx.device)
            causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
            same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)  # (B, T, T)
            base_mask = same_doc & causal.unsqueeze(0)
            for window in unique_windows:
                if window >= 0 and window < T:
                    win_ok = (pos.unsqueeze(1) - pos.unsqueeze(0)) <= window
                    masks[window] = (base_mask & win_ok.unsqueeze(0)).unsqueeze(1)
                else:
                    masks[window] = base_mask.unsqueeze(1)
        return masks

    def _compute_read(self, h_a, h_b, h_last, intervention=None):
        """Strictly convex norm-matched AttnRes Read gate at Pass 2 entrance."""
        if intervention == "off":
            return h_last, None
        d = h_last.size(-1)
        H = torch.stack([h_a, h_b, h_last], dim=-2)  # (B, T, 3, d)
        K = F.rms_norm(H.float(), (d,), eps=1e-6)     # (B, T, 3, d)
        bias = self.read_bias.float()

        if self.read_mode == "static" or intervention == "static":
            s = bias.view(1, 1, 3)
        elif self.read_mode == "convex":
            s = bias + (K @ self.read_q.float()) / math.sqrt(d)
        elif self.read_mode == "conditioned":
            read_scale = self.read_w_a.size(1) ** -0.5
            q_t = ((F.rms_norm(h_last.float(), (d,), eps=1e-6) @ self.read_w_a.float()) @ self.read_w_b.float()) * read_scale
            s = bias + (K * q_t.unsqueeze(-2)).sum(dim=-1) / math.sqrt(d)
        else:
            raise ValueError(f"Unsupported read_mode: {self.read_mode}")

        w = F.softmax(s, dim=-1)
        if intervention == "shuffle":
            B, T, _ = h_last.shape
            w_bt = w.expand(B, T, 3).reshape(B * T, 3)
            gen = torch.Generator(device=w.device)
            gen.manual_seed(12345)
            perm = torch.randperm(B * T, generator=gen, device=w.device)
            w = w_bt[perm].reshape(B, T, 3)

        rms_last = h_last.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()  # (B, T, 1)
        out = (w.unsqueeze(-1) * (K * rms_last.unsqueeze(-2))).sum(dim=-2).to(h_last.dtype)
        return out, w

    def _run_step(self, x, x0, idx, cos_sin, step_tuple, kv_cache, block_mask, is_last_kv_layer):
        """Execute a single scheduled logical block step."""
        logical_i, phys_i, pass_idx = step_tuple
        block = self.transformer.h[phys_i]

        if self.delayed_loop and pass_idx >= 1:
            alpha = self.pass2_alpha.to(x.dtype)
            r_eff = 1.0 + alpha * (self.resid_lambdas[logical_i].to(x.dtype) - 1.0)
            x0_eff = alpha * self.x0_lambdas[logical_i].to(x.dtype)
            x = r_eff * x + x0_eff * x0
            pass2_scale = alpha
        else:
            x = self.resid_lambdas[logical_i] * x + self.x0_lambdas[logical_i] * x0
            pass2_scale = None

        ve = None
        ve_gate_override = None
        if not (self.config.ve_mode == "none_pass2" and pass_idx >= 1):
            ve_key = str(logical_i) if self.config.ve_mode == "untied_all" else str(phys_i)
            if ve_key in self.value_embeds:
                ve = self.value_embeds[ve_key](idx).to(x.dtype)
            if pass_idx >= 1 and str(logical_i) in self.loop_ve_gates:
                ve_gate_override = self.loop_ve_gates[str(logical_i)]

        attn_gain = self.loop_norm_attn[logical_i] if self.loop_norm_attn is not None else None
        mlp_gain = self.loop_norm_mlp[logical_i] if self.loop_norm_mlp is not None else None
        mlp_lora = None
        if self.loop_lora_a is not None and pass_idx >= 1:
            lora_key = f"{min(pass_idx, self.config.loop_reps - 1)}_{phys_i}"
            mlp_lora = (self.loop_lora_a[lora_key], self.loop_lora_b[lora_key])

        x = block(
            x, ve, cos_sin, self.window_sizes[logical_i], kv_cache,
            logical_layer_idx=logical_i,
            ve_gate_override=ve_gate_override,
            apply_xsa=(logical_i in self.xsa_layers),
            attn_norm_gain=attn_gain,
            mlp_norm_gain=mlp_gain,
            mlp_lora=mlp_lora,
            pass2_alpha=pass2_scale,
            block_mask=block_mask,
            is_last_kv_layer=is_last_kv_layer,
        )
        return x

    def _unused_pass2_zero(self, dtype, device, include_backout=False):
        """Touch skipped Phase-2 parameters with 0*p so MuonAdamW never sees grad=None."""
        acc = torch.zeros((), dtype=dtype, device=device)
        if self.pass2_alpha is not None and self.pass2_alpha.requires_grad:
            acc = acc + self.pass2_alpha.sum().to(dtype) * 0.0
        for p in (self.read_bias, self.read_q, self.read_w_a, self.read_w_b):
            if p is not None and p.requires_grad:
                acc = acc + p.sum().to(dtype) * 0.0
        for p in self.loop_ve_gates.parameters():
            if p.requires_grad:
                acc = acc + p.sum().to(dtype) * 0.0
        if self.config.ve_mode == "untied_all":
            for logical_i, _, pass_idx in self.schedule:
                if pass_idx >= 1 and str(logical_i) in self.value_embeds:
                    for p in self.value_embeds[str(logical_i)].parameters():
                        if p.requires_grad:
                            acc = acc + p.sum().to(dtype) * 0.0
        if self.loop_norm_attn is not None:
            for logical_i, _, pass_idx in self.schedule:
                if pass_idx >= 1:
                    if self.loop_norm_attn[logical_i].requires_grad:
                        acc = acc + self.loop_norm_attn[logical_i].sum().to(dtype) * 0.0
                    if self.loop_norm_mlp[logical_i].requires_grad:
                        acc = acc + self.loop_norm_mlp[logical_i].sum().to(dtype) * 0.0
        if self.loop_lora_a is not None:
            for p in self.loop_lora_a.values():
                if p.requires_grad:
                    acc = acc + p.sum().to(dtype) * 0.0
            for p in self.loop_lora_b.values():
                if p.requires_grad:
                    acc = acc + p.sum().to(dtype) * 0.0
        if include_backout and self.backout_lambda.requires_grad:
            acc = acc + self.backout_lambda.sum().to(dtype) * 0.0
        return acc

    def _project_logits(self, x):
        x = norm(x)
        softcap = 15
        logits = self.lm_head(x)
        logits = logits[..., :self.config.vocab_size]
        logits = logits.float()
        logits = softcap * torch.tanh(logits / softcap)
        return logits

    def _get_backout_layer(self):
        if self.config.backout_mode == "off":
            return None
        if self.config.backout_mode == "pass1_end":
            return self.config.loop_start + self.config.loop_len - 1
        return self.config.n_layer // 2

    def _run_backbone(self, idx, kv_cache=None, intervention=None, loop_reps_override=None):
        B, T = idx.size()
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == COMPUTE_DTYPE, f"Rotary embeddings must be in {COMPUTE_DTYPE}, got {self.cos.dtype}"

        active_schedule = self._active_schedule(loop_reps_override=loop_reps_override)
        doc_masks = self._build_doc_masks(idx, active_schedule) if kv_cache is None else {}

        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]

        x = self._embed_and_smear(idx, kv_cache=kv_cache)
        x0 = x

        backout_layer = self._get_backout_layer()
        x_backout = None
        h_a = h_b = h_last = None
        tap_a, tap_b, tap_last = self.read_tap_layers if self.read_tap_layers is not None else (-1, -1, -1)
        read_done = False

        num_steps = len(active_schedule)
        for step_idx, step_tuple in enumerate(active_schedule):
            logical_i, phys_i, pass_idx = step_tuple

            if self.read_mode != "none" and not read_done and pass_idx == 1 and logical_i == self.read_entry_layer:
                read_out, _ = self._compute_read(h_a, h_b, h_last, intervention=intervention)
                if self.delayed_loop:
                    x = x + self.pass2_alpha.to(x.dtype) * (read_out - x)
                else:
                    x = read_out
                read_done = True

            win = self.window_sizes[logical_i][0]
            block_mask = doc_masks.get(win)
            is_last_kv = (step_idx == num_steps - 1) if kv_cache is not None else None
            x = self._run_step(x, x0, idx, cos_sin, step_tuple, kv_cache, block_mask, is_last_kv)

            if self.read_mode != "none" and pass_idx == 0:
                if logical_i == tap_a:
                    h_a = x
                if logical_i == tap_b:
                    h_b = x
                if logical_i == tap_last:
                    h_last = x

            if backout_layer is not None and logical_i == backout_layer:
                x_backout = x

        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout

        if not self.loop_active and loop_reps_override is None and torch.is_grad_enabled():
            x = x + self._unused_pass2_zero(x.dtype, x.device, include_backout=(backout_layer is not None and x_backout is None))

        return self._project_logits(x)

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
        logits = self._run_backbone(idx, kv_cache=kv_cache)
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        return logits

    def forward_eval(
        self,
        idx,
        targets=None,
        intervention=None,
        loop_reps_override=None,
        loss_reduction='mean',
    ):
        """Non-compiled evaluation forward supporting Read interventions and variable loop_reps."""
        assert intervention in (None, "normal", "off", "shuffle", "static"), f"Invalid intervention: {intervention}"
        logits = self._run_backbone(idx, kv_cache=None, intervention=intervention, loop_reps_override=loop_reps_override)
        if targets is not None:
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
        return logits

    @torch.no_grad()
    def forward_diagnostics(self, idx, targets, token_bytes=None):
        """
        Run Pass 1 vs Pass 2 Logit Lens and state-drift diagnostics.
        Applies coda layers (after loop) + final norm + lm_head to h_pass1_end vs h_pass2_end.
        """
        B, T = idx.size()
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        active_schedule = self._active_schedule()
        doc_masks = self._build_doc_masks(idx, active_schedule)
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        x = self._embed_and_smear(idx, kv_cache=None)
        x0 = x
        backout_layer = self._get_backout_layer()
        x_backout = None

        h_a = h_b = h_last = None
        tap_a, tap_b, tap_last = self.read_tap_layers if self.read_tap_layers is not None else (-1, -1, -1)
        read_done = False
        read_weights = None

        h_pass1_end = None
        h_pass2_end = None
        x_backout_p1 = None
        if self.is_looped:
            pass1_end_layer = self.config.loop_start + self.config.loop_len - 1
            pass2_end_layer = self.config.loop_start + self.config.loop_reps * self.config.loop_len - 1
            coda_steps = [s for s in active_schedule if s[0] > pass2_end_layer]
        else:
            pass1_end_layer = self.config.n_layer - 1
            pass2_end_layer = self.config.n_layer - 1
            coda_steps = []

        for step_tuple in active_schedule:
            logical_i, phys_i, pass_idx = step_tuple

            if self.read_mode != "none" and not read_done and pass_idx == 1 and logical_i == self.read_entry_layer:
                read_out, read_weights = self._compute_read(h_a, h_b, h_last)
                if self.delayed_loop:
                    x = x + self.pass2_alpha.to(x.dtype) * (read_out - x)
                else:
                    x = read_out
                read_done = True

            win = self.window_sizes[logical_i][0]
            x = self._run_step(x, x0, idx, cos_sin, step_tuple, None, doc_masks.get(win), None)

            if self.read_mode != "none" and pass_idx == 0:
                if logical_i == tap_a:
                    h_a = x
                if logical_i == tap_b:
                    h_b = x
                if logical_i == tap_last:
                    h_last = x

            if backout_layer is not None and logical_i == backout_layer:
                x_backout = x

            if logical_i == pass1_end_layer:
                h_pass1_end = x
                x_backout_p1 = x_backout
            if logical_i == pass2_end_layer:
                h_pass2_end = x

        if h_pass2_end is None:
            # e.g., delayed_loop with loop_active=False -> Pass 2 skipped
            h_pass2_end = h_pass1_end

        # Full Pass-2 (actual model) logits
        x_p2_final = x - self.backout_lambda.to(x.dtype) * x_backout if x_backout is not None else x
        logits2 = self._project_logits(x_p2_final)

        # Pass-1 Logit Lens: apply coda layers directly to h_pass1_end
        if self.is_looped and self.loop_active:
            x_p1 = h_pass1_end
            for step_tuple in coda_steps:
                logical_i = step_tuple[0]
                win = self.window_sizes[logical_i][0]
                x_p1 = self._run_step(x_p1, x0, idx, cos_sin, step_tuple, None, doc_masks.get(win), None)
                if backout_layer is not None and logical_i == backout_layer:
                    x_backout_p1 = x_p1
            if x_backout_p1 is not None:
                x_p1 = x_p1 - self.backout_lambda.to(x_p1.dtype) * x_backout_p1
            logits1 = self._project_logits(x_p1)
        else:
            logits1 = logits2

        # Compute BPB & Logit-Lens metrics over valid targets
        valid = targets >= 0
        V = logits2.size(-1)
        nll1 = F.cross_entropy(logits1.view(-1, V), targets.view(-1), ignore_index=-1, reduction='none').view(B, T)
        nll2 = F.cross_entropy(logits2.view(-1, V), targets.view(-1), ignore_index=-1, reduction='none').view(B, T)

        if token_bytes is not None:
            y_safe = torch.where(valid, targets, torch.zeros_like(targets))
            num_bytes = torch.where(valid, token_bytes[y_safe], torch.zeros_like(targets, dtype=token_bytes.dtype))
            byte_mask = num_bytes > 0
            total_bytes = num_bytes.sum().item()
            if total_bytes > 0:
                bpb_pass1 = (nll1 * byte_mask).sum().item() / (math.log(2) * total_bytes)
                bpb_pass2 = (nll2 * byte_mask).sum().item() / (math.log(2) * total_bytes)
            else:
                bpb_pass1 = float('inf')
                bpb_pass2 = float('inf')
        else:
            n_valid = valid.sum().item()
            if n_valid > 0:
                bpb_pass1 = (nll1 * valid).sum().item() / (math.log(2) * n_valid)
                bpb_pass2 = (nll2 * valid).sum().item() / (math.log(2) * n_valid)
            else:
                bpb_pass1 = float('inf')
                bpb_pass2 = float('inf')

        if valid.any():
            l1_v = logits1[valid]
            l2_v = logits2[valid]
            t_v = targets[valid]
            log_p1 = F.log_softmax(l1_v, dim=-1)
            log_p2 = F.log_softmax(l2_v, dim=-1)
            p1 = log_p1.exp()
            p2 = log_p2.exp()

            pred1 = l1_v.argmax(dim=-1)
            pred2 = l2_v.argmax(dim=-1)
            c1 = pred1 == t_v
            c2 = pred2 == t_v

            top1_flip_rate = (pred1 != pred2).float().mean().item()
            wrong_to_right = ((~c1) & c2).float().mean().item()
            right_to_wrong = (c1 & (~c2)).float().mean().item()
            mean_delta_p = (p2.max(dim=-1).values - p1.max(dim=-1).values).mean().item()
            kl_p2_p1 = (p2 * (log_p2 - log_p1)).sum(dim=-1).clamp_min(0.0).mean().item()
        else:
            top1_flip_rate = 0.0
            wrong_to_right = 0.0
            right_to_wrong = 0.0
            mean_delta_p = 0.0
            kl_p2_p1 = 0.0

        h1_f = h_pass1_end.float()
        h2_f = h_pass2_end.float()
        cos_h_p1_p2 = F.cosine_similarity(h1_f, h2_f, dim=-1).mean().item()
        rel_drift_h_p1_p2 = ((h2_f - h1_f).norm(dim=-1) / h1_f.norm(dim=-1).clamp_min(1e-6)).mean().item()

        read_weights_mean = read_weights.float().mean(dim=(0, 1)).tolist() if read_weights is not None else None
        pass2_alpha = float(self.pass2_alpha.item()) if self.pass2_alpha is not None else None

        return {
            "bpb_pass1": bpb_pass1,
            "bpb_pass2": bpb_pass2,
            "top1_flip_rate": top1_flip_rate,
            "wrong_to_right": wrong_to_right,
            "right_to_wrong": right_to_wrong,
            "mean_delta_p": mean_delta_p,
            "kl_p2_p1": kl_p2_p1,
            "cos_h_p1_p2": cos_h_p1_p2,
            "rel_drift_h_p1_p2": rel_drift_h_p1_p2,
            "read_weights_mean": read_weights_mean,
            "pass2_alpha": pass2_alpha,
        }

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """
        朴素的流式自回归推理。
        为了让它超级简单，我们假设：
        - batch size 为 1
        - ids 和产出的 token 是简单的 Python 列表和 int
        """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device) # 加上 batch 维
        for _ in range(max_tokens):
            logits = self.forward(ids) # (B, T, vocab_size)
            logits = logits[:, -1, :] # (B, vocab_size)
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token

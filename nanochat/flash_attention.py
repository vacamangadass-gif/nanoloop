"""
统一的 Flash Attention 接口，支持 FA3/SDPA 自动切换。

导出与 FA3 API 完全一致的 `flash_attn` 模块，但在不兼容的 CUDA GPU、MPS 和 CPU 上
回退到 PyTorch SDPA。

用法（FA3 的即插即用替代品）：
    from nanochat.flash_attention import flash_attn

    # 训练（无 KV cache）
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)

    # 推理（带 KV cache）
    y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
"""
import torch
import torch.nn.functional as F


# =============================================================================
# 检测：尝试在 CUDA GPU 上加载 FA3
# =============================================================================
def _load_flash_attention_3():
    """尝试加载 Flash Attention 3。"""
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        # FA3 内核目前为 Hopper (sm90)、Ada (sm89) 和 Ampere (sm80/sm86) 编译
        # Blackwell (sm100) 在 FA3 重新编译或 FA4 发布之前需要 SDPA 回退
        import os
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        from kernels import get_kernel, has_kernel
        # varunneal 内核在 H100/Hopper 上效果更好
        if major == 9:
            hf_kernel = "varunneal/flash-attention-3"
            return get_kernel(hf_kernel).flash_attn_interface
        else:
            hf_kernel = "kernels-community/flash-attn3"
            if has_kernel(hf_kernel):
                return get_kernel(hf_kernel).flash_attn_interface
            else:
                return None

    except Exception:
        return None


_fa3 = _load_flash_attention_3()
HAS_FA3 = _fa3 is not None

# 测试用覆盖：设为 'fa3'、'sdpa' 或 None（自动）
_override_impl = None


def _resolve_use_fa3():
    """根据可用性、覆盖设置和 dtype，一次性决定是否使用 FA3。"""
    if _override_impl == 'fa3':
        assert HAS_FA3, "Cannot override to FA3: not available on this hardware"
        return True
    if _override_impl == 'sdpa':
        return False
    if HAS_FA3:
        # FA3 Hopper 内核只支持 bf16 和 fp8；fp16/fp32 必须使用 SDPA 回退
        from nanochat.common import COMPUTE_DTYPE
        if COMPUTE_DTYPE == torch.bfloat16:
            return True
        return False
    return False

USE_FA3 = _resolve_use_fa3()


# =============================================================================
# SDPA 辅助函数
# =============================================================================
def _sdpa_attention(q, k, v, window_size, enable_gqa):
    """
    带滑动窗口支持的 SDPA 注意力。
    q, k, v 的形状为 (B, H, T, D)。
    """
    Tq = q.size(2)
    Tk = k.size(2)
    window = window_size[0]

    # 完整上下文，长度相同
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)

    # 单个 token 生成
    if Tq == 1:
        if window >= 0 and window < Tk:
            # window 是我们需要包含的"左侧"token（总共 window + 1 个 key）
            start = max(0, Tk - (window + 1))
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # 滑动窗口/分块推理需要显式掩码
    device = q.device
    # 对于分块推理（Tq != Tk），is_causal 与缓存位置不对齐 => 构造显式 bool 掩码
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx

    # 滑动窗口（左侧）
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)

    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)

# =============================================================================
# 公共 API：与 FA3 接口一致
# =============================================================================
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """
    训练用的 Flash Attention（无 KV cache）。

    参数：
        q, k, v: 形状为 (B, T, H, D) 的张量
        causal: 是否使用因果掩码
        window_size: (left, right) 滑动窗口。-1 表示不限。

    返回：
        形状为 (B, T, H, D) 的输出张量
    """
    if USE_FA3:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    # SDPA 回退：把 (B, T, H, D) 转置成 (B, H, T, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)  # q, k数量不同就用分组注意力
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)  # 转回 (B, T, H, D)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=False, window_size=(-1, -1)):
    """
    推理用的带 KV cache 的 Flash Attention。

    FA3 会原地更新 k_cache/v_cache。我们的 SDPA 回退也做同样的事。

    参数：
        q: 查询，形状 (B, T_new, H, D)
        k_cache, v_cache: 预分配的缓存张量，形状 (B, T_max, H_kv, D)
        k, v: 要插入的新 key/value，形状 (B, T_new, H_kv, D)
        cache_seqlens: 缓存的当前位置，形状 (B,) int32
        causal: 是否使用因果掩码
        window_size: (left, right) 滑动窗口。-1 表示不限。

    返回：
        形状为 (B, T_new, H, D) 的输出张量
    """
    if USE_FA3:
        return _fa3.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
            causal=causal, window_size=window_size
        )

    # SDPA 回退：手动管理 KV cache
    B, T_new, H, D = q.shape
    pos = cache_seqlens[0].item()  # 假设 batch 内位置一致

    # 把新的 k, v 插入缓存（原地更新，与 FA3 行为一致）
    if k is not None and v is not None:
        k_cache[:, pos:pos+T_new, :, :] = k  # 新产生的k，v加入到cache里面
        v_cache[:, pos:pos+T_new, :, :] = v

    # 取到当前位置 + 新 token 为止的完整缓存
    end_pos = pos + T_new
    k_full = k_cache[:, :end_pos, :, :]   # 只截取有数值的的cache，若引入其它为0的槽位则造成注意力分数计算混乱
    v_full = v_cache[:, :end_pos, :, :]

    # 转置成 SDPA 布局：(B, T, H, D) -> (B, H, T, D)
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k_full.transpose(1, 2)
    v_sdpa = v_full.transpose(1, 2)

    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    y_sdpa = _sdpa_attention(q_sdpa, k_sdpa, v_sdpa, window_size, enable_gqa)

    return y_sdpa.transpose(1, 2)  # 转回 (B, T, H, D)


# =============================================================================
# 导出：flash_attn 模块接口（FA3 的即插即用替代品）
# =============================================================================
from types import SimpleNamespace
flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
)

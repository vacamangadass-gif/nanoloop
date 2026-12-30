"""
模型高效推理引擎。

一切都围绕 token 序列工作：
- 用户可以把 token 序列发送给引擎
- 引擎返回下一个 token

注意：
- 引擎对分词一无所知，它纯粹处理 token id 序列。

整个设计尽可能高效。
"""

import torch
import torch.nn.functional as F
import signal
import warnings
from contextlib import contextmanager
from collections import deque
from nanochat.common import compute_init, autodetect_device_type, COMPUTE_DTYPE
from nanochat.checkpoint_manager import load_model

# -----------------------------------------------------------------------------
# 计算器工具辅助函数
@contextmanager
def timeout(duration, formula):
    def timeout_handler(signum, frame):
        raise Exception(f"'{formula}': timed out after {duration} seconds")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(duration)
    yield
    signal.alarm(0)

def eval_with_timeout(formula, max_time=3):
    try:
        with timeout(max_time, formula):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                return eval(formula, {"__builtins__": {}}, {})
    except Exception as e:
        signal.alarm(0)
        # print(f"Warning: Failed to eval {formula}, exception: {e}") # 计算器用法错误可以忽略
        return None

def use_calculator(expr):
    """
    安全地评估一个 Python 表达式。
    同时支持数学表达式和字符串操作（如 .count()）
    """
    # 去掉数字中的逗号
    expr = expr.replace(",", "")

    # 检查是否是纯数学表达式（旧行为）
    if all([x in "0123456789*+-/.() " for x in expr]):
        if "**" in expr:  # 禁用幂运算符
            return None
        return eval_with_timeout(expr)

    # 检查是否是我们支持的字符串操作
    # 允许：字符串（单/双引号）、.count()、字母、数字、空格、括号
    allowed_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ "
    if not all([x in allowed_chars for x in expr]):
        return None

    # 禁用危险模式
    dangerous_patterns = ['__', 'import', 'exec', 'eval', 'compile', 'open', 'file',
                         'input', 'raw_input', 'globals', 'locals', 'vars', 'dir',
                         'getattr', 'setattr', 'delattr', 'hasattr']
    expr_lower = expr.lower()
    if any(pattern in expr_lower for pattern in dangerous_patterns):
        return None

    # 目前只允许 .count() 方法（以后可以扩展）
    if '.count(' not in expr:
        return None

    # 带超时地评估
    return eval_with_timeout(expr)

# -----------------------------------------------------------------------------
class KVCache:
    """
    为 Flash Attention 3 的 flash_attn_with_kvcache API 设计的 KV Cache。

    与 FA2 风格缓存的关键区别：
    - 张量形状是 (B, T, H, D) 而不是 (B, H, T, D)
    - FA3 在 flash_attn_with_kvcache 过程中原地更新缓存
    - 通过 cache_seqlens 张量按 batch 元素跟踪位置
    """

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        # 预分配缓存张量：(n_layers, B, T, H, D)
        self.k_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.v_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        # 每个 batch 元素当前的序列长度（FA3 需要 int32）
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        # 前一个 token 的归一化嵌入，用于 smear（由模型前向传播设置）
        self.prev_embedding = None

    def reset(self):
        """把缓存重置为空状态。"""
        self.cache_seqlens.zero_()
        self.prev_embedding = None

    def get_pos(self):
        """获取当前位置（假设所有 batch 元素位置相同）。"""
        return self.cache_seqlens[0].item()

    def get_layer_cache(self, layer_idx):
        """返回指定层的 (k_cache, v_cache) 视图。"""
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def advance(self, num_tokens):
        """把缓存位置向前推进 num_tokens。"""
        self.cache_seqlens += num_tokens

    def prefill(self, other):
        """
        把另一个缓存中的 KV 拷贝到当前缓存。
        用于先做 batch=1 的 prefill，然后并行生成多个样本的场景。
        """
        assert self.get_pos() == 0, "Cannot prefill a non-empty KV cache"
        assert self.n_layers == other.n_layers and self.n_heads == other.n_heads and self.head_dim == other.head_dim
        assert self.max_seq_len >= other.max_seq_len
        other_pos = other.get_pos()
        self.k_cache[:, :, :other_pos, :, :] = other.k_cache[:, :, :other_pos, :, :]
        self.v_cache[:, :, :other_pos, :, :] = other.v_cache[:, :, :other_pos, :, :]
        self.cache_seqlens.fill_(other_pos)
        # 拷贝 smear 状态：把 batch=1 的 prev_embedding 扩展到 num_samples
        if other.prev_embedding is not None:
            self.prev_embedding = other.prev_embedding.expand(self.batch_size, -1, -1).clone()

# -----------------------------------------------------------------------------
@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    """从形状为 (B, vocab_size) 的 logits 中采样一个下一个 token。返回 (B, 1)。"""
    assert temperature >= 0.0, "temperature must be non-negative"
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        vals, idx = torch.topk(logits, k, dim=-1)
        vals = vals / temperature
        probs = F.softmax(vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=rng)
        return idx.gather(1, choice)
    else:
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=rng)

# -----------------------------------------------------------------------------

class RowState:
    # 生成过程中每行的状态跟踪
    def __init__(self, current_tokens=None):
        self.current_tokens = current_tokens or [] # 这一行的当前 token 序列
        self.forced_tokens = deque() # 待强制注入的 token 队列
        self.in_python_block = False # 是否处于 python 代码块中
        self.python_expr_tokens = [] # 当前 python 表达式的 token
        self.completed = False # 这一行是否已完成生成

class Engine:

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer # 工具调用需要

    @torch.inference_mode()
    def generate(self, tokens, num_samples=1, max_tokens=None, temperature=1.0, top_k=None, seed=42):
        """和 generate 相同，但先做单次 prefill，然后克隆 KV 缓存。"""
        assert isinstance(tokens, list) and isinstance(tokens[0], int), "expecting list of ints"
        device = self.model.get_device()
        # 按计算 dtype 分配 KV 缓存，这样与 forward 输出的 dtype 一致
        dtype = COMPUTE_DTYPE
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)

        # 获取协调工具使用状态机所需的特殊 token
        get_special = lambda s: self.tokenizer.encode_special(s)
        python_start = get_special("<|python_start|>")
        python_end = get_special("<|python_end|>")
        output_start = get_special("<|output_start|>")
        output_end = get_special("<|output_end|>")
        assistant_end = get_special("<|assistant_end|>") # 如果采样到它，该行结束
        bos = self.tokenizer.get_bos_token_id() # 如果采样到它，该行结束

        # 1) 对 prompt token 做一次 batch 1 的 prefill
        m = self.model.config
        kv_model_kwargs = {"num_heads": m.n_kv_head, "head_dim": m.n_embd // m.n_head, "num_layers": m.n_layer}
        kv_cache_prefill = KVCache(
            batch_size=1,
            seq_len=len(tokens),
            device=device,
            dtype=dtype,
            **kv_model_kwargs,
        )
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        logits = self.model.forward(ids, kv_cache=kv_cache_prefill)
        logits = logits[:, -1, :].expand(num_samples, -1)  # (num_samples, vocab_size)

        # 2) 为每个样本/行复制 KV 缓存
        kv_length_hint = (len(tokens) + max_tokens) if max_tokens is not None else self.model.config.sequence_len
        kv_cache_decode = KVCache(
            batch_size=num_samples,
            seq_len=kv_length_hint,
            device=device,
            dtype=dtype,
            **kv_model_kwargs,
        )
        kv_cache_decode.prefill(kv_cache_prefill)
        del kv_cache_prefill # 不再需要这块内存了

        # 3) 初始化每个样本的状态
        row_states = [RowState(tokens.copy()) for _ in range(num_samples)]

        # 4) 主生成循环
        num_generated = 0
        while True:
            # 停止条件：达到 max tokens
            if max_tokens is not None and num_generated >= max_tokens:
                break
            # 停止条件：所有行都已完成
            if all(state.completed for state in row_states):
                break

            # 为每行采样下一个 token
            next_ids = sample_next_token(logits, rng, temperature, top_k)  # (B, 1)
            sampled_tokens = next_ids[:, 0].tolist()

            # 处理每一行：选择下一个 token、更新状态、可选工具调用
            token_column = [] # 每行的下一个 token id
            token_masks = [] # 每行的掩码（是采样 (1) 还是强制 (0)）
            for i, state in enumerate(row_states):
                # 选择这一行的下一个 token
                is_forced = len(state.forced_tokens) > 0 # 队列中是否有等待强制注入的 token？
                token_masks.append(0 if is_forced else 1) # 强制为 0，采样为 1
                next_token = state.forced_tokens.popleft() if is_forced else sampled_tokens[i]
                token_column.append(next_token)
                # 更新这一行的状态，加入下一个 token
                state.current_tokens.append(next_token)
                # 遇到 <|assistant_end|> 或 <|bos|> 时，标记该行完成
                if next_token == assistant_end or next_token == bos:
                    state.completed = True
                # 处理工具逻辑
                if next_token == python_start:
                    state.in_python_block = True
                    state.python_expr_tokens = []
                elif next_token == python_end and state.in_python_block:
                    state.in_python_block = False
                    if state.python_expr_tokens:
                        expr = self.tokenizer.decode(state.python_expr_tokens)
                        result = use_calculator(expr)
                        if result is not None:
                            result_tokens = self.tokenizer.encode(str(result))
                            state.forced_tokens.append(output_start)
                            state.forced_tokens.extend(result_tokens)
                            state.forced_tokens.append(output_end)
                    state.python_expr_tokens = []
                elif state.in_python_block:
                    state.python_expr_tokens.append(next_token)

            # 产出这一列的 token
            yield token_column, token_masks
            num_generated += 1

            # 为下一次迭代准备 logits
            ids = torch.tensor(token_column, dtype=torch.long, device=device).unsqueeze(1)
            logits = self.model.forward(ids, kv_cache=kv_cache_decode)[:, -1, :]  # (B, vocab_size)

    def generate_batch(self, tokens, num_samples=1, **kwargs):
        """
        非流式批量生成，只返回最终的 token 序列。
        返回 token 序列列表（list of list of ints）。
        终止 token（assistant_end、bos）不会包含在结果中。
        """
        assistant_end = self.tokenizer.encode_special("<|assistant_end|>")
        bos = self.tokenizer.get_bos_token_id()
        results = [tokens.copy() for _ in range(num_samples)]
        masks = [[0] * len(tokens) for _ in range(num_samples)]
        completed = [False] * num_samples
        for token_column, token_masks in self.generate(tokens, num_samples, **kwargs):
            for i, (token, mask) in enumerate(zip(token_column, token_masks)):
                if not completed[i]:
                    if token == assistant_end or token == bos:
                        completed[i] = True
                    else:
                        results[i].append(token)
                        masks[i].append(mask)
            # 如果所有行都已完成则停止
            if all(completed):
                break
        return results, masks


if __name__ == "__main__":
    """
    快速内联测试，确保朴素的慢速 model.generate 函数
    与这里更快的 Engine.generate 函数等价。
    """
    import time
    # 初始化计算
    device_type = autodetect_device_type()
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    # 加载模型和分词器
    model, tokenizer, meta = load_model("base", device, phase="eval")
    bos_token_id = tokenizer.get_bos_token_id()
    # 常见超参数
    kwargs = dict(max_tokens=64, temperature=0.0)
    # 设置起始 prompt
    prompt_tokens = tokenizer.encode("The chemical formula of water is", prepend=bos_token_id)
    # 使用 model.generate() 函数生成参考序列
    generated_tokens = []
    torch.cuda.synchronize()
    t0 = time.time()
    stream = model.generate(prompt_tokens, **kwargs)
    for token in stream:
        generated_tokens.append(token)
        chunk = tokenizer.decode([token])
        print(chunk, end="", flush=True)
    print()
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Reference time: {t1 - t0:.2f}s")
    reference_ids = generated_tokens
    # 用 Engine 生成 token
    generated_tokens = []
    engine = Engine(model, tokenizer)
    stream = engine.generate(prompt_tokens, num_samples=1, **kwargs) # 注意：以 fp32 运行
    torch.cuda.synchronize()
    t0 = time.time()
    for token_column, token_masks in stream:
        token = token_column[0] # 只打印第一行
        generated_tokens.append(token)
        chunk = tokenizer.decode([token])
        print(chunk, end="", flush=True)
    print()
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Engine time: {t1 - t0:.2f}s")
    # 比较两个序列
    for i in range(len(reference_ids)):
        if reference_ids[i] != generated_tokens[i]:
            print(f"Mismatch at {i}: {reference_ids[i]} != {generated_tokens[i]}")
            break
    print(f"Match: {reference_ids == generated_tokens}")

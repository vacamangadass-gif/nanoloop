"""nanochat 的最小化 FP8 训练实现——仅支持 tensorwise 动态缩放。

用约 150 行代码即插即用地替代 torchao 的 Float8Linear（约 2000 行）。
我们只需要 "tensorwise" 方案（每个张量一个标量缩放因子），不需要 torchao
的全部通用性（rowwise 缩放、FSDP float8 all-gather、DTensor、tensor
subclass 分发表等）。

FP8 训练的工作原理
======================
标准的 Linear 层前向做一次矩阵乘法，反向做两次：
  forward:      output     = input      @ weight.T
  backward:     grad_input = grad_output @ weight
                grad_weight= grad_output.T @ input

FP8 训练把这三个矩阵乘法都包一层：
  1. 为每个操作数计算 scale = FP8_MAX / max(|tensor|)
  2. 量化：fp8_tensor = clamp(tensor * scale, -FP8_MAX, FP8_MAX).to(fp8)
  3. 通过 torch._scaled_mm 做矩阵乘法（cuBLAS FP8 内核，比 bf16 快约 2 倍）
  4. 反量化：_scaled_mm 内部使用逆缩放因子完成

关键洞察：torch._scaled_mm 和 float8 dtype 都是 PyTorch 内建能力。
torchao 只是围绕这些原语做的编排。我们可以直接调用它们。

FP8 dtype 的选择
================
有两种 FP8 格式。按照标准惯例，我们两种都用：
  - float8_e4m3fn: 4 位指数、3 位尾数，范围 [-448, 448]
    精度更高（尾数位更多），用于输入和权重。
  - float8_e5m2:   5 位指数、2 位尾数，范围 [-57344, 57344]
    范围更广（指数位更多），用于可能很大的梯度。

torch._scaled_mm 的内存布局要求
=====================================
cuBLAS FP8 内核有特定的内存布局要求：
  - 第一个参数 (A): 必须是行主序（contiguous）
  - 第二个参数 (B): 必须是列主序（B.t().contiguous().t()）
如果 B 由转置一个连续张量得到（例如 weight.t()），它已经是列主序——无需拷贝。
否则我们使用 _to_col_major()。

这与 torchao 的做法有何不同
========================================
torchao 使用 "tensor subclass" 架构：Float8TrainingTensor 是 torch.Tensor 的
子类，把 FP8 数据、缩放因子和元数据打包在一起。它实现 __torch_dispatch__，
用一个分发表拦截每个 aten 操作（mm、t、reshape、clone……），并以 FP8 感知的
方式处理。当你调用
  output = input @ weight.T
@ 操作符会分派到 aten.mm，然后被拦截并路由到 torch._scaled_mm。这需要约
2000 行代码，因为你需要为每个可能接触 FP8 张量的张量操作写一个 handler。

我们采用更简单的做法：一个 autograd.Function（_Float8Matmul），接收全精度输入，
在内部量化为 FP8，调用 _scaled_mm，返回全精度输出。标记 @allow_in_graph 后
torch.compile 会把它当作一个不透明节点，而不是试图在里面追踪。

两者在 torch.compile 视角下的权衡：
  - torchao: compile 分解 tensor subclass（通过 __tensor_flatten__），
    把每个单独操作（amax、scale、cast、_scaled_mm）都看作独立的图节点。
    Inductor 可以把它们与周围操作融合（例如把 amax 计算与前一层的激活函数融合）。
  - ours: compile 只看到一个不透明调用。它可以优化 FP8 Linear 周围的一切
    （注意力、归一化等），但不能跨越这个边界做融合。

两者调用的是完全相同的 cuBLAS _scaled_mm 内核——GPU 矩阵乘法完全相同。
区别只在"胶水"操作（amax、scale、cast），与矩阵乘法相比它们很小。
实际上这意味着我们的版本稍快（编译开销更小、没有 tensor subclass 分派成本），
但在 torch.compile 下可能产生略有不同的浮点舍入路径，因为 Inductor
生成的图不同。eager 模式下数值逐位一致。
"""

import torch
import torch.nn as nn

from nanochat.common import COMPUTE_DTYPE

# 从全零张量计算缩放因子时避免除零
EPS = 1e-12


@torch.no_grad()
def _to_fp8(x, fp8_dtype):
    """用 tensorwise 缩放把张量动态量化为 FP8。

    "Tensorwise" 指整个张量只用一个标量缩放因子（与 "rowwise" 相对，
    rowwise 为每一行单独计算缩放）。Tensorwise 更快，
    因为缩放由 cuBLAS 处理；rowwise 需要 CUTLASS 内核。

    返回 (fp8_data, inverse_scale)，供 torch._scaled_mm 使用。
    """
    fp8_max = torch.finfo(fp8_dtype).max
    # 计算整个张量的最大绝对值
    amax = x.float().abs().max()
    # 缩放把 [0, amax] 映射到 [0, fp8_max]。用 float64 做除法，
    # 确保 torch.compile 与 eager 模式的数值一致。
    # （torchao 也做同样的升精度——不这样做 compile/eager 可能产生分歧）
    scale = fp8_max / amax.double().clamp(min=EPS)
    scale = scale.float()
    # 量化：缩放到 FP8 范围，饱和截断（clamp 防止转换时溢出——
    # PyTorch 默认是回绕而不是饱和），然后转成 FP8
    x_scaled = x.float() * scale
    x_clamped = x_scaled.clamp(-fp8_max, fp8_max)
    x_fp8 = x_clamped.to(fp8_dtype)
    # _scaled_mm 期望的是我们缩放因子的*倒数*（矩阵乘法时它乘以这个值，
    # 把 FP8 值转换回原始范围）
    inv_scale = scale.reciprocal()
    return x_fp8, inv_scale


def _to_col_major(x):
    """把二维张量的内存重排为列主序布局。

    torch._scaled_mm 要求第二个操作数是列主序。
    技巧：转置 -> contiguous（强制按转置后的顺序拷贝一份）-> 再转置。
    结果逻辑形状不变，但步长变成列主序，
    例如 [M, N] 张量的步长从 (N, 1) 变成 (1, M)。
    """
    return x.t().contiguous().t()


# allow_in_graph 告诉 torch.compile 把这个当作不透明操作——
# dynamo 不会尝试把它分解成更小的操作。模块 docstring 里讲了
# 这与 torchao 的 tensor subclass 做法有何不同。
@torch._dynamo.allow_in_graph
class _Float8Matmul(torch.autograd.Function):
    """Linear 层三个 FP8 GEMM 的自定义 autograd。

    forward 把输入和权重量化到 FP8，并保存量化后的张量和缩放因子供 backward 使用。
    """

    @staticmethod
    def forward(ctx, input_2d, weight):
        # 把两个操作数量化为 e4m3（精度更高的格式）
        input_fp8, input_inv = _to_fp8(input_2d, torch.float8_e4m3fn)
        weight_fp8, weight_inv = _to_fp8(weight, torch.float8_e4m3fn)
        ctx.save_for_backward(input_fp8, input_inv, weight_fp8, weight_inv)

        # output = input @ weight.T
        # input_fp8 是 [B, K] 连续 = 行主序（适合第一个参数）
        # weight_fp8 是 [N, K] 连续，所以 weight_fp8.t() 是 [K, N]，
        # 步长 (1, K) = 列主序（适合第二个参数，无需拷贝！）
        output = torch._scaled_mm(
            input_fp8,
            weight_fp8.t(),
            scale_a=input_inv,
            scale_b=weight_inv,
            out_dtype=input_2d.dtype,
            # use_fast_accum=True 用较低精度累加点积。
            # 精度略低但实测更快。前向的标准做法；
            # 反向我们用 False 以获得更精确的梯度。
            use_fast_accum=True,
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        in_fp8, in_inv, w_fp8, w_inv = ctx.saved_tensors

        # === GEMM 1: grad_input = grad_output @ weight ===
        # 形状：[B, N] @ [N, K] -> [B, K]
        # 梯度用 e5m2（范围更广），权重用 e4m3（精度更高）
        go_fp8, go_inv = _to_fp8(grad_output, torch.float8_e5m2)
        # go_fp8 是 [B, N] 连续 = 行主序，适合第一个参数
        # w_fp8 是 [N, K] 连续 = 行主序，第二个参数需要列主序
        w_col = _to_col_major(w_fp8)
        grad_input = torch._scaled_mm(
            go_fp8,
            w_col,
            scale_a=go_inv,
            scale_b=w_inv,
            out_dtype=grad_output.dtype,
            use_fast_accum=False,
        )

        # === GEMM 2: grad_weight = grad_output.T @ input ===
        # 形状：[N, B] @ [B, K] -> [N, K]
        # go_fp8 是 [B, N] 连续，我们需要 go.T = [N, B] 作为第一个参数。
        # 转置得到列主序，但第一个参数需要行主序，
        # 所以必须调用 .contiguous() 在物理上重排内存。
        go_T = go_fp8.t().contiguous()  # [N, B] 行主序
        in_col = _to_col_major(in_fp8)    # [B, K] 列主序
        grad_weight = torch._scaled_mm(
            go_T,
            in_col,
            scale_a=go_inv,
            scale_b=in_inv,
            out_dtype=grad_output.dtype,
            use_fast_accum=False,
        )

        return grad_input, grad_weight


class Float8Linear(nn.Linear):
    """nn.Linear 的即插即用替代品，计算用 FP8。

    权重和偏置保持原始精度（例如 fp32/bf16）。
    只有矩阵乘法通过 _Float8Matmul autograd 函数以 FP8 执行。
    """

    def forward(self, input):
        # 把输入转成 COMPUTE_DTYPE（通常是 bf16），因为 _scaled_mm 期望
        # 低精度输入，而且我们不再依赖 autocast 来做这件事。
        input = input.to(COMPUTE_DTYPE)
        # _scaled_mm 只支持二维张量，所以把 batch 维展平
        orig_shape = input.shape
        input_2d = input.reshape(-1, orig_shape[-1])
        output = _Float8Matmul.apply(input_2d, self.weight)
        output = output.reshape(*orig_shape[:-1], output.shape[-1])
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output

    @classmethod
    def from_float(cls, mod):
        """从 nn.Linear 创建 Float8Linear，共享同一个 weight 和 bias。

        使用 meta device 避免分配临时权重张量——我们在 meta 上创建模块外壳
        （只有形状/dtype，不占内存），然后把 .weight 和 .bias
        指向原模块的参数。
        """
        with torch.device("meta"):
            new_mod = cls(mod.in_features, mod.out_features, bias=False)
        new_mod.weight = mod.weight
        new_mod.bias = mod.bias
        return new_mod


class Float8LinearConfig:
    """与 torchao API 兼容的最小配置。只支持 tensorwise 方案。"""

    @staticmethod
    def from_recipe_name(recipe_name):
        if recipe_name != "tensorwise":
            raise ValueError(
                f"Only 'tensorwise' recipe is supported, got '{recipe_name}'. "
                f"Rowwise/axiswise recipes require the full torchao library."
            )
        return Float8LinearConfig()


def convert_to_float8_training(module, *, config=None, module_filter_fn=None):
    """把模块中所有 nn.Linear 层替换为 Float8Linear。

    以后序遍历（先子后父）遍历模块树，替换每个通过可选过滤器的 nn.Linear。
    新的 Float8Linear 共享原 weight 和 bias 张量——没有拷贝，不增加额外内存。

    参数：
        module: 要转换的根模块。
        config: Float8LinearConfig（为了 API 兼容而接受，只支持 tensorwise）。
        module_filter_fn: 可选的 filter(module, fqn) -> bool。只有匹配的 Linear
            会被转换。常见用途：跳过维度不能被 16 整除的层
            （H100 上 FP8 矩阵乘法的硬件要求）。
    """
    def _convert(mod, prefix=""):
        for name, child in mod.named_children():
            fqn = f"{prefix}.{name}" if prefix else name
            _convert(child, fqn)
            if isinstance(child, nn.Linear) and not isinstance(child, Float8Linear):
                if module_filter_fn is None or module_filter_fn(child, fqn):
                    setattr(mod, name, Float8Linear.from_float(child))

    _convert(module)
    return module

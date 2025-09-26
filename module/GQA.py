import torch
import torch.nn as nn
import torch.nn.functional as F
from .ModelConfig import ModelConfig
import math
from .model_utils import check_nan

"""标准多头注意力 (MHA)：

    假设有 N 个查询头（Q heads）。
    
    那么就有 N 个独立的键头（K heads）和 N 个独立的值头（V heads）。
    
    每个Q头只与它自己对应的K头和V头进行计算。
    
    优点：模型质量高，表达能力强。
    
    缺点：在自回归生成时，需要缓存的KV Cache非常大（大小与KV头的数量成正比），反复读取这个巨大的Cache会成为推理速度的瓶颈。"""


"""多查询注意力 (MQA)：

    有 N 个查询头。
    
    但只有1个键头和1个值头，被所有 N 个查询头共享。
    
    优点：极大地减小了KV Cache的大小，显著提升了推理速度。
    
    缺点：所有Q头共享同一套K/V，可能会导致模型表达能力下降，从而影响模型质量。"""


"""分组查询注意力 (GQA)：

    GQA是上述两者的折中方案。
    
    它将 N 个查询头分成 G 个组，每组有 N/G 个查询头。
    
    它创建 G 个键头和 G 个值头。
    
    同一组内的所有查询头，共享同一个键头和值头。
    
    优点：既通过共享K/V头显著减小了KV Cache的大小（是MHA的1/G），又不像MQA那样极端地只使用一个K/V头，从而更好地平衡了推理速度和模型性能。"""



"""
旋转位置编码
在RoPE出现之前，主要有两种位置编码方法：

绝对位置编码 (Absolute Positional Embedding, APE)：为每个位置（0, 1, 2...）创建一个固定的或可学习的向量，然后将它**“加”**到对应的词元嵌入上。这是原始Transformer论文中的做法。

相对位置编码 (Relative Positional Embedding, RPE)：在计算注意力分数时，额外**“加入”**一个代表两个词元之间相对距离的偏置项。

RoPE 提出了一种全新的、更优雅的思路：它不是通过“加法”来注入位置信息，而是通过“旋转”。

核心思想：对于一个词元的查询向量（Query）和键向量（Key），RoPE会根据该词元的绝对位置，对这两个向量进行一定角度的旋转。这个巧妙的设计使得任意两个词元之间的注意力分数，最终只取决于它们的相对位置。

如何实现的？
RoPE并不在复杂的高维空间中直接进行旋转。它首先将一个 d 维的词元向量（无论是Q还是K），两两一组地拆分成 d/2 个二维向量。
例如，一个 d=48 维的向量 v 会被看作：[(v₀, v₁), (v₂, v₃), (v₄, v₅), ..., (v₄₆, v₄₇)]
这相当于将一个高维空间分解成了 d/2 个独立的二维“旋转平面”。

那么在一个二维平面上旋转后的值该怎么计算呢？
v^'_{2i} = v_{2i}*cos(m\\theta_{i})-v_{2i+1}*sin(m\\theta_{i})
v^'_{2i+1} = v_{2i}*sin(m\\theta_{i})+v_{2i+1}*cos(m\\theta_{i}))，i\in{0,1,2,...,d/2}

为什么要将高维空间的旋转分解成D/2个独立的二维平面旋转

线性代数的举证乘法在几何意义上就是对一个向量的旋转(线性变换)，即一个D维向量的旋转需要点乘一个DxD的矩阵，当纬度很大是这个参数占用的空间是很大的，尤其是对m个位置进行旋转
"""

class GQA(nn.Module):
    def __init__(self, args):
        super(GQA, self).__init__()
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        assert args.n_heads % self.n_kv_heads == 0

        model_parallel_size = 1
        self.n_local_heads = args.n_heads // model_parallel_size
        self.n_local_kv_heads = self.n_kv_heads // model_parallel_size

        self.n_rep = self.n_local_heads //self.n_local_kv_heads
        self.head_dim = args.dim // args.n_heads

        self.wq = nn.Linear(args.dim, args.n_heads*self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)

        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout

        # 检查是否使⽤Flash Attention（需要PyTorch >= 2.0）。
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        # self.flash = False
        if not self.flash:
        # 若不⽀持Flash Attention，则使⽤⼿动实现的注意⼒机制，并设置mask。
            print("WARNING: using slow attention. Flash Attention requires PyTorch >=2.0")
            # 创建⼀个上三⻆矩阵，⽤于遮蔽未来信息。
            mask = torch.full((1, 1, args.max_seq_len, args.max_seq_len), float("-inf"))
            mask = torch.triu(mask, diagonal=1)
            # 注册为模型的缓冲区
            self.register_buffer("mask", mask)

    # 注意：此处的dim应为 dim//n_head，因为我们是对每个head进⾏旋转嵌⼊
    '''
    核心思想：

    将一个d维的词向量看作是d/2个二维复数。

    对于位置为m的词，其查询向量q和键向量k中的每一个二维复数，都会被旋转一个角度m * θ_i，其中θ_i是预先定义好的旋转频率。

    关键优势：通过这种方式，两个不同位置m和n的向量之间的点积（这是注意力计算的核心），其结果只与它们的相对位置 m-n 有关，而与它们的绝对位置无关。这使得模型天然地具备了强大的相对位置感知能力，并且能很好地扩展到更长的文本序列。
    '''


    def repeat_kv(self,x: torch.Tensor, n_rep: int) -> torch.Tensor:
        """在GQA中，查询（Q）头的数量（n_heads）多于键/值（KV）头的数量(n_kv_heads)。
        例如，Llama 2 70B模型中，Q头有64个，而KV头只有8个，它们被分成了8组，每8个Q头共享一组K/V头。"""
        # 获取输⼊张量的形状：批量⼤⼩、序列⻓度、键/值对头的数量、每个头的维度⼤⼩
        bs, slen, n_kv_heads, head_dim = x.shape
        # 如果重复次数为1，则不需要重复，直接返回原始张量
        if n_rep == 1:
            return x
        # 对张量进⾏扩展和重塑操作以重复键值对
        return (
            x[:, :, :, None, :]  # 在第四个维度（头的维度前）添加⼀个新的维度
            .expand(bs, slen, n_kv_heads, n_rep, head_dim)  # 将新添加的维度扩展到n_rep⼤⼩，实现重复的效果
            .reshape(bs, slen, n_kv_heads * n_rep, head_dim)  # 重新塑形，合并键/值对头的数量和重复次数的维度
        )

    def reshape_for_broadcast(self, freqs_cis: torch.Tensor, x: torch.Tensor):
        # 获取x的维度数
        ndim = x.ndim
        # 断⾔，确保1在x的维度范围内
        assert 0 <= 1 < ndim
        # 断⾔，确保freqs_cis的形状与x的第⼆维和最后⼀维相同
        assert freqs_cis.shape == (x.shape[1], x.shape[-1])
        # 构造⼀个新的形状，除了第⼆维和最后⼀维，其他维度都为1，这样做是为了能够将freqs_cis与x进⾏⼴播操作
        shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
        # 将freqs_cis调整为新的形状，并返回
        return freqs_cis.view(shape)

    def apply_rotary_emb(self,xq: torch.Tensor,xk: torch.Tensor,freqs_cos: torch.Tensor,freqs_sin: torch.Tensor):
        # -> Tuple[torch.Tensor, torch.Tensor]
        # 将查询和键张量转换为浮点数，并重塑形状以分离实部和虚部
        xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
        xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)
        # 重新塑形频率张量以进⾏⼴播
        freqs_cos = self.reshape_for_broadcast(freqs_cos, xq_r)
        freqs_sin = self.reshape_for_broadcast(freqs_sin, xq_r)

        # 应⽤旋转，分别计算旋转后的实部和虚部
        xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
        xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
        xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos
        # 将最后两个维度合并，并还原为原始张量的形状
        xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        return xq_out.type_as(xq), xk_out.type_as(xk)

    def forward(self, x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor):
        # 获取批次⼤⼩和序列⻓度，[batch_size, seq_len, dim]
        # 计算查询（Q）、键（K）、值（V）。
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)

        # 调整形状以适应头的维度。
        xq_nope = xq.view(x.shape[0], x.shape[1], self.n_local_heads, self.head_dim)
        xk_nope = xk.view(x.shape[0], x.shape[1], self.n_local_kv_heads, self.head_dim)
        xv_nope = xv.view(x.shape[0], x.shape[1], self.n_local_kv_heads, self.head_dim)

        # 应⽤旋转位置嵌⼊（RoPE）。
        # freqs_cos, freqs_sin = self.precompute_freqs_cis(self.head_dim, x.shape[1])
        xq, xk = self.apply_rotary_emb(xq_nope, xk_nope, freqs_cos, freqs_sin)
        # 对键和值进⾏扩展以适应重复次数。
        xk = self.repeat_kv(xk, self.n_rep)
        xv = self.repeat_kv(xv_nope, self.n_rep)
        # 将头作为批次维度处理。
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # 使⽤Flash Attention。
        if self.flash:
            output = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=None, dropout_p=self.dropout if self.training else 0., is_causal=True)
        else:
            # 使⽤⼿动实现的注意⼒机制。
            scores = torch.matmul(xq, xk.transpose(2, 3)) / math.sqrt(self.head_dim)
            assert hasattr(self, 'mask')
            scores = scores + self.mask[:, :, :x.shape[1], :x.shape[1]]
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            scores = self.attn_dropout(scores)
            output = torch.matmul(scores, xv)
        # 恢复时间维度并合并头。
        output = output.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        # 最终投影回残差流。
        output = self.wo(output)
        output = self.resid_dropout(output)
        return output


if __name__=="__main__":
    args = ModelConfig()
    # 创建Attention实例
    attention_model = GQA(args)
    # 模拟输⼊数据
    batch_size = 1
    seq_len = 50  # 假设实际使⽤的序列⻓度为50
    dim = args.dim
    x = torch.rand(batch_size, seq_len, dim)  # 随机⽣成输⼊张量
    # 运⾏Attention模型
    output = attention_model(x)
    # attention出来之后的形状 依然是[batch_size, seq_len, dim]
    print("Output shape:", output.shape)
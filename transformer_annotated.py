import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ScaledDotProductAttention(nn.Module):
    """
    缩放点积注意力机制 (Scaled Dot-Product Attention)
    核心公式: Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V
    """
    def __init__(self, d_k):
        super(ScaledDotProductAttention, self).__init__()
        self.d_k = d_k # 注意力头部的维度

    def forward(self, q, k, v, mask=None):
        # 1. 计算 Q * K^T
        # q 的形状: (batch_size, n_heads, seq_len, d_k)
        # k.transpose(-2, -1) 形状: (batch_size, n_heads, d_k, seq_len)
        # scores 形状: (batch_size, n_heads, seq_len, seq_len)，表示序列中每个词与其他词的相似度得分
        scores = torch.matmul(q, k.transpose(-2, -1))
        
        # 2. 缩放 (除以 sqrt(d_k))
        # 为什么缩放？因为当 d_k 很大时，点积的结果会非常大，导致 softmax 进入梯度消失区（变得极度平缓），网络无法学习。
        scores = scores / math.sqrt(self.d_k)
        
        # 3. 掩码机制 (可选，通常用于 Decoder 防止看到未来信息，或 Padding 忽略填充词)
        if mask is not None:
            # 将掩码为 0 的位置设为一个极小的负数（如 -1e9），这样在 softmax 后其概率接近于 0
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 4. Softmax 归一化
        # 在最后一个维度（即 seq_len）上进行 softmax，确保每个词对其他所有词的注意力权重之和为 1
        attn_weights = F.softmax(scores, dim=-1)
        
        # 5. 乘以 V (加权求和)
        # attn_weights 的形状: (batch_size, n_heads, seq_len, seq_len)
        # v 的形状: (batch_size, n_heads, seq_len, d_v)
        # output 形状: (batch_size, n_heads, seq_len, d_v)
        output = torch.matmul(attn_weights, v)
        
        return output, attn_weights

class MultiHeadAttention(nn.Module):
    """
    多头注意力机制 (Multi-Head Attention)
    核心思想: 将高维的隐藏向量分割成多个“头”(heads), 不同的头关注输入序列的不同子空间（如语法、语义、语气等），最后拼接起来。
    """
    def __init__(self, d_model, n_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        
        self.d_model = d_model   # 比如 512
        self.n_heads = n_heads   # 比如 8
        self.d_k = d_model // n_heads # 比如 512 / 8 = 64
        
        # 定义用于生成 Q, K, V 的线性映射（全连接层）
        # 这里是一次性计算所有头的 Q,K,V，提高 GPU 并行计算效率
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # 最后输出的线性映射层
        self.W_o = nn.Linear(d_model, d_model)
        
        # 实例化单个头内部的点积注意力计算对象
        self.attention = ScaledDotProductAttention(self.d_k)
        
    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        
        # 1. 线性投影并分头 (Linear Projections and split into heads)
        # view(): 拆分维度 => (batch_size, seq_len, n_heads, d_k)
        # transpose(): 交换维度 => (batch_size, n_heads, seq_len, d_k)
        # 现在的形状可以直接传入 ScaledDotProductAttention 中，把 (seq_len, d_k) 视作独立矩阵运算
        q = self.W_q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # 2. 执行注意力机制计算
        # output_heads 的形状: (batch_size, n_heads, seq_len, d_k)
        output_heads, attn_weights = self.attention(q, k, v, mask)
        
        # 3. 拼接所有的头 (Concatenate the heads back together)
        # contiguous(): 确保内存连续
        # view(): 拼接回 d_model 维度 => (batch_size, seq_len, d_model)
        output_concat = output_heads.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # 4. 最后一次线性映射 (Final Linear Projection)
        output = self.W_o(output_concat)
        
        return output

class PositionwiseFeedForward(nn.Module):
    """
    位置前馈网络 (Position-wise Feed-Forward Network, FFN)
    核心功能: Attention 层捕捉了全局的长距离依赖，而 FFN（包含隐层膨胀、激活函数）主要负责增加非线性表达能力。
    被认为是模型存储具体知识/事实的地方。
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        # 第一个线性层：通常把维度放大 4 倍 (如 512 -> 2048)
        self.w_1 = nn.Linear(d_model, d_ff)
        # 第二个线性层：将维度缩小回原大小 (如 2048 -> 512)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU() # 在一些变体中可能是 GELU 

    def forward(self, x):
        # x 先放大，经过 ReLU 引入非线性和稀疏化激活特征，再应用 dropout，最后通过第二层缩小回去
        return self.w_2(self.dropout(self.activation(self.w_1(x))))

class PositionalEncoding(nn.Module):
    """
    位置编码 (Positional Encoding)
    由于 Transformer 抛弃了 RNN/LSTM 的顺序输入机制而采用并行处理，模型本身感知不到词的位置信息。
    必须通过位置编码向嵌入(Embedding)注入位置信号。使用三角函数能让不同位置有一定的周期规律。
    """
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        # 创建一个位置编码矩阵，形状为 (max_len, d_model)，初始化为全 0
        pe = torch.zeros(max_len, d_model)
        
        # 创建一个绝对位置的索引列向量，形状为 (max_len, 1)，包含 [0, 1, 2, ..., max_len-1]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算除数项 div_term = exp( \frac{2i}{d_{model}} * (-log(10000.0)) )等价于下面的分母
        # 控制各个维度的正余弦函数的频率
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # 核心在于交替赋值正弦和余弦函数:
        # 偶数维度 (0, 2, 4...) 赋值 正弦函数 sine
        pe[:, 0::2] = torch.sin(position * div_term)
        # 奇数维度 (1, 3, 5...) 赋值 余弦函数 cosine
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 增加一个 batch 维度，方便和输入相加 -> (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # 将 pe 注册为 buffer，表示它是模型状态的一部分，但不参与反向传播计算梯度（因为它已经是固定的规则函数）
        self.register_buffer('pe', pe)

    def forward(self, x):
        # 获取对应序列长度的位置编码，然后与输入相加 (Residual)
        # x的形状: (batch_size, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return x

class EncoderLayer(nn.Module):
    """
    单个编码器块 (Encoder Layer)
    包含了完整的一层 Transformer Encoder，主要流程:
    输入 -> 多头注意力 -> Dropout -> 残差连接与 LayerNorm -> 前馈网络 -> Dropout -> 残差连接与 LayerNorm -> 输出
    """
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        # Layer Normalization 负责稳定训练过程。它在每个词向量的隐层维度(dim=d_model)上做归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # 【子层 1】多头自注意力 (Multi-Head Self-Attention): 全局信息交互
        attn_out = self.self_attn(q=x, k=x, v=x, mask=mask)
        # 【残差连接 1 + LayerNorm 1】(ResNet 的思想解决深层网络梯度消失)
        # 也可以在进入 Attn 前进行 norm (Pre-Norm)，这在现代大模型如 GPT/LLaMA 中更为常见。
        x = self.norm1(x + self.dropout1(attn_out))
        
        # 【子层 2】前馈网络 (Feed Forward): 局部非线性建模
        ff_out = self.feed_forward(x)
        # 【残差连接 2 + LayerNorm 2】
        x = self.norm2(x + self.dropout2(ff_out))
        
        return x

class TransformerEncoder(nn.Module):
    """
    完整的 Transformer 编码器 (Transformer Encoder) -> BERT / GPT 等架构的基础组件
    包含: 词嵌入 -> 位置编码 -> N 个堆叠的 Encoder Layer
    """
    def __init__(self, vocab_size, d_model=512, n_heads=8, d_ff=2048, num_layers=6, dropout=0.1, max_len=5000):
        super(TransformerEncoder, self).__init__()
        self.d_model = d_model
        
        # 词嵌入层 (Word Embedding): 把离散词汇 id 映射为连续高维实数向量
        self.embedding = nn.Embedding(vocab_size, d_model)
        # 位置编码层 (Positional Encoding)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        # N个堆叠的 Encoder 块组成深度模型 (如 6 层, GPT3是96层)
        # nn.ModuleList 可以让我们轻松包裹和遍历任意层的子模块
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # 1. 对 Token 执行词嵌入，并且通常乘以 sqrt(d_model) 放大数值以便与加法的 Positional Encoding 处于同一数量级
        x = self.embedding(x) * math.sqrt(self.d_model)
        
        # 2. 注入位置信息，并且使用一次 Dropout 以增强正则化
        x = self.pos_encoding(x)
        x = self.dropout(x)
        
        # 3. 数据穿过每一层 Encoder Layer
        for layer in self.layers:
            x = layer(x, mask)
            
        return x

if __name__ == "__main__":
    # 模拟简单的测试前向传播
    batch_size = 2
    seq_len = 10
    vocab_size = 1000
    d_model = 512
    
    # 随机生成一些词索引作为输入 (类似 ["你好", "世界", "..."])
    dummy_input = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    # 初始化整个模型(Encoder 层面)
    model = TransformerEncoder(vocab_size=vocab_size, d_model=d_model, num_layers=2)
    
    print(f"输入 Tensor 形状: {dummy_input.shape}") # (2, 10)
    
    # 前向传播 (Forward pass)
    output = model(dummy_input)
    
    # 最终输出通常为三维张量 -> [Batch Size, 序列长度, 维度]
    print(f"输出 Tensor 形状: {output.shape}") 
    assert output.shape == (batch_size, seq_len, d_model), "形状计算错误"
    print("模型运行成功无异常！")

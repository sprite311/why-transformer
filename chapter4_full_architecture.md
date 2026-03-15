# 第四章：升华——从自注意力到完整架构

> 前三章我们建立了 Transformer 的核心引擎——自注意力机制。但一台引擎不等于一辆完整的汽车。这一章，我们来看 Transformer 是如何在引擎之上搭建出完整的"汽车"的，每一个零部件**为什么必须存在**、**解决了什么问题**。

---

## 4.1 多头注意力（Multi-Head Attention）：为什么一个"专家"不够？

### 4.1.1 单头注意力的局限性

上一章我们讲的注意力机制是"单头"的——整个 Attention 用一组 Q、K、V 来捕捉词与词之间的关系。

但自然语言中的关系是**多维度、多层次**的。一句话里同时存在着各种不同类型的关联：

以这句话为例：
> *"小明昨天在学校把作业交给了老师，因为他今天要请假。"*

这句话里同时蕴含着：
- **指代关系**："他" → 指小明
- **时间关系**："昨天"和"今天"表示时间先后
- **因果关系**："因为...要请假" → 所以才"昨天交作业"
- **角色关系**："小明"是主语/动作发出者，"老师"是接收者
- **地点关系**："在学校"修饰了"交作业"的地点

如果只有一组 Q、K、V（一个"专家"），它需要**同时**捕捉所有这些不同类型的关系。这就像让一个人同时当裁判、解说员和教练——角色冲突，哪个都做不好。

### 4.1.2 多头的设计思路

Transformer 的解决方案，来自一个朴素但有效的工程思想：

**"一个人做不好多件事，那就雇多个人，每人专注一件事。"**

具体做法：
1. 将 Q、K、V 的维度**切分**成多份（比如 8 份），每份叫一个"头（Head）"
2. 每个头用自己独立的一小组 Q、K、V 参数去做注意力计算
3. 每个头在训练过程中自然地会**专注于不同类型的关系**
4. 最后把所有头的输出**拼接（Concatenate）**起来

```
原始向量维度: 512

分成 8 个头，每个头维度: 512 ÷ 8 = 64

Head 1: 专注语法关系     → 输出(64维)
Head 2: 专注指代关系     → 输出(64维)
Head 3: 专注位置/时间关系 → 输出(64维)
Head 4: 专注因果逻辑     → 输出(64维)
... × 8

拼接: [Head1 | Head2 | ... | Head8] → 恢复到 512 维
```

### 4.1.4 为什么不是简单地跑 8 次完整 Attention？

关键的精妙之处在于：**总计算量基本不变！**

- 跑 1 次完整 512 维的 Attention：矩阵乘法规模 = $512 × 512 = 262,144$
- 跑 8 次 64 维的 Attention：矩阵乘法规模 = $8 × (64 × 64) = 32,768$

后者只有前者的 1/8！所以多头注意力不是在原来基础上堆 8 倍计算量，而是把一个大任务拆成了多个小任务，总成本几乎不变，但表达能力大大增强。这就是"分而治之"策略的威力。

> 📊 **张量视角（Tensor Shape）**：
> 下面的图解展示了 PyTorch 是如何做到“在一瞬间算完 8 个头”的。秘诀就在于对维度的“变魔术（View / Transpose）”。

```mermaid
graph TD
    classDef tensor fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef op fill:#fff3e0,stroke:#e65100,stroke-width:2px,stroke-dasharray: 5 5;

    X["输入 Q 张量<br/>[batch, seq_len, 512]"]:::tensor
    Proj["线性映射 W_Q"]:::op
    X --> Proj

    Split("view() & transpose()拆分通道"):::op
    Proj -->|"映射后依然是<br/>[batch, seq_len, 512]"| Split

    subgraph "底层并行的高维空间运算（8个头部同时进行！）"
        Heads["8 个独立工作组<br/>形状变为: [batch, 8, seq_len, 64]"]:::tensor
    end
    Split --> Heads
    
    Attn("Scaled Dot-Product Attention"):::op
    Heads -->|"将 [seq_len, 64] 视为独立矩阵运算"| Attn
    
    Concat("transpose() & view() 重新揉捏维度"):::op
    Attn -->|"输出为 [batch, 8, seq_len, 64]"| Concat

    Merge["恢复原貌：合并张量<br/>[batch, seq_len, 512]"]:::tensor
    Concat --> Merge
    
    Final("最后一次线性映射 W_O"):::op
    Merge --> Final
```

> 📊 **张量视角（Tensor Shape）**：
> 下面的图解展示了 PyTorch 是如何做到“在一瞬间算完 8 个头”的。秘诀就在于对维度的“变魔术（View / Transpose）”。

```mermaid
graph TD
    classDef tensor fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef op fill:#fff3e0,stroke:#e65100,stroke-width:2px,stroke-dasharray: 5 5;

    X["输入 Q 张量<br/>[batch, seq_len, 512]"]:::tensor
    Proj["线性映射 W_Q"]:::op
    X --> Proj

    Split("view() & transpose()拆分通道"):::op
    Proj -->|"映射后依然是<br/>[batch, seq_len, 512]"| Split

    subgraph "底层并行的高维空间运算（8个头部同时进行！）"
        Heads["8 个独立工作组<br/>形状变为: [batch, 8, seq_len, 64]"]:::tensor
    end
    Split --> Heads
    
    Attn("Scaled Dot-Product Attention"):::op
    Heads -->|"将 [seq_len, 64] 视为独立矩阵运算"| Attn
    
    Concat("transpose() & view() 重新揉捏维度"):::op
    Attn -->|"输出为 [batch, 8, seq_len, 64]"| Concat

    Merge["恢复原貌：合并张量<br/>[batch, seq_len, 512]"]:::tensor
    Concat --> Merge
    
    Final("最后一次线性映射 W_O"):::op
    Merge --> Final
```

### 4.1.5 一个惊人的发现

Google 在论文中可视化了不同注意力头学到的模式，发现它们确实各自关注不同的关系。这不是预先规定的，而是模型在训练过程中**自己涌现出来的分工**。这就像你雇了 8 个人，没分配谁干什么，但他们自己协调出了最优的分工方案。

### 💻 源码映射：多头注意力的实现

看看真正的代码是怎么"切分"和"拼接"的。注意代码里的注释，特别是对张量维度的变换。

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads # 核心：将维度均分给每个头
        
        # 定义用于生成 Q, K, V 的线性映射
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(self.d_k)
        
    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        
        # 1. 线性投影并分头 (Linear Projections and split into heads)
        # view 拆分维度 => (batch_size, seq_len, n_heads, d_k)
        # transpose 交换维度 => (batch_size, n_heads, seq_len, d_k)
        q = self.W_q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # 2. 所有头"并行"执行注意力机制计算
        output_heads, attn_weights = self.attention(q, k, v, mask)
        
        # 3. 拼接所有的头 (Concatenate)
        # 恢复回 (batch_size, seq_len, d_model)
        output_concat = output_heads.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # 4. 最后一次线性映射
        return self.W_o(output_concat)
```

**Why the code looks like this?**
- 为什么不写 8 个 `for` 循环来算每个头？在深度学习中，**能矩阵运算的绝不用循环**。通过 `view()` 和 `transpose()` 重塑张量形状，PyTorch 可以在底层 GPU 上瞬间完成所有头的并行计算。这就是工程实现的智慧。

---

## 4.2 位置编码（Positional Encoding）：解决"失忆症"

### 4.2.1 一个被 Attention 制造出来的新问题

我们在第一章庆祝了 Attention 抛弃了 RNN 的串行结构。但现在发现，我们在甩掉麻烦的同时，也甩掉了一样宝贝：**词序信息**。

RNN 天然知道词序——因为它就是一个一个处理的，第 1 个处理的就是第 1 个词。

但 Attention 是**同时并行处理所有词**的。在矩阵运算中：

```
"猫 吃 鱼" 和 "鱼 吃 猫"
```

这两句话如果不考虑位置，经过一模一样的 Attention 计算，得到的结果是**完全相同的**！因为矩阵乘法不关心元素的顺序。

**这是灾难性的。** 语言中词序承载了大量核心含义——主谓关系、修饰关系、因果关系都依赖于词序。

### 4.2.2 解决思路：既然模型不知道顺序，那就明确告诉它

Transformer 的方案非常直接：**在输入的时候，给每个词的向量加上一个"位置信号"，让模型知道这个词在第几个位置。**

```
输入 = 词向量(Embedding) + 位置向量(Positional Encoding)
```

这就像给考试卷上的每道题编上题号——题目内容是词向量，题号是位置编码。

### 4.2.3 为什么用正弦/余弦函数？（而不是简单编号 1, 2, 3...）

这是一个经常被问到的好问题。答案涉及三层考量：

**第一层：不能用整数编号**
如果位置 1 = 1.0，位置 100 = 100.0，位置 1000 = 1000.0，那位置编码的数值范围太大了，会淹没词向量本身的语义信息（词向量通常在 ±1 附近）。

**第二层：需要支持"相对位置"**
我们不仅需要模型知道"第 3 个词"和"第 7 个词"，更需要它知道"这两个词相距 4 个位置"。正弦和余弦函数有一个精妙的数学性质：

$$PE(pos + k) \text{ 可以表示为 } PE(pos) \text{ 的线性变换}$$

这意味着模型可以通过简单的矩阵运算，从绝对位置推导出相对位置关系。

**第三层：需要泛化到训练中没见过的长度**
正弦和余弦函数是连续的周期函数。即使训练时最长句子是 500 个词，模型在推理时遇到 600 个词，位置编码依然可以自然产生——不像编号表那样"超出范围就崩溃"。

### 4.2.4 位置编码的具体公式

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$
$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

- `pos`：词在句子中的位置（第几个词）
- `i`：向量维度中的第几个分量
- `d_model`：模型隐藏层维度（如 512）

**直觉理解**：不同维度使用不同频率的波——低维度用低频波（捕捉远距离位置差异），高维度用高频波（捕捉近距离位置差异）。这就像时钟上：秒针（高频）告诉你精确时刻，时针（低频）告诉你大致时段。多种频率组合起来，每个位置都有独一无二的"指纹"。

### 💻 源码映射：向词向量中注入位置信号

因为位置编码是固定的数学公式，不需要模型“训练”，因此我们在代码中用 `register_buffer` 来存储它。

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        # 创建 [max_len, d_model] 全零矩阵
        pe = torch.zeros(max_len, d_model)
        # 获取绝对位置 [max_len, 1]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算除数项，控制正余弦频率
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # 偶数维度赋值 sine，奇数维度赋值 cosine
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0) # 加上 batch 维度: (1, max_len, d_model)
        # register_buffer 意味着 pe 随模型保存，但不需要梯度更新
        self.register_buffer('pe', pe)

    def forward(self, x):
        # 取对应序列长度的 PE，使用残差连接将位置信号"加"入原始词向量
        x = x + self.pe[:, :x.size(1), :]
        return x
```

**Why the code looks like this?**
- 为什么不把位置编码 concat （拼接）到词向量后面，而是“相加”？因为高维空间具有极大的冗余度。研究表明，在 512 的高维空间中，直接相加既能完美保留语义信息，又能完美保留位置信息，同时极大减少了计算开销。

---

## 4.3 前馈网络（FFN）：Attention 之后为什么还需要再加工？

### 4.3.1 Attention 做完了什么、还缺什么？

经过多头注意力后，每个词的向量已经融合了上下文信息（"我知道周围有谁、谁和我关系最强"）。

但这远远不够。Attention 做的本质上是**信息的"搬运"和"混合"**——它决定了"从哪里取信息"，但没有对信息进行**深加工**。

**打个比方**：Attention 像一个厨师去市场采购食材——精心挑选了最好的牛肉、蔬菜、调料。但买完之后你不能直接端上桌，还需要**烹饪**——切丁、翻炒、调味。前馈网络就是这个"烹饪"环节。

### 4.3.2 FFN 的结构

前馈网络的结构出奇地简单：

$$FFN(x) = \text{ReLU}(xW_1 + b_1)W_2 + b_2$$

就是两层全连接网络，中间夹一个非线性激活函数（ReLU）。

- **第一层** $W_1$：把 512 维扩展到 2048 维（放大 4 倍）
- **ReLU激活**：引入非线性（没有它，多层线性变换等价于一层）
- **第二层** $W_2$：压缩回 512 维

### 4.3.3 为什么要先升维再降维？

这又是一个精妙的设计。

**原因**：升维其实是在"打开"信息的空间。在低维空间里纠缠在一起的特征，到了高维空间更容易被分开和处理。就像一团揉在一起的毛线在桌面（2D）上很难解开，但拎到空中（3D）就容易展开了。

处理完之后再降回原始维度，是为了保持输入输出尺寸一致，方便后续层堆叠。

### 4.3.4 为什么每个位置独立处理？

FFN 对每个位置的向量**独立**做相同的操作（不像 Attention 需要看所有位置）。

这是因为**职责分工**：
- **Attention 负责"交流"** → 在词与词之间传递和融合信息
- **FFN 负责"思考"** → 对每个位置聚合来的信息进行独立的深加工

两者配合，就完成了"先收集情报，再独立分析"的完整流程。

### 💻 源码映射：极其干净的非线性加工

```python
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        # w_1: 把维度放大 4 倍 (512 -> 2048)
        self.w_1 = nn.Linear(d_model, d_ff)
        # w_2: 缩小回原大小 (2048 -> 512)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU() # 提供非线性表达能力

    def forward(self, x):
        # 放大 -> 激活 -> [丢弃] -> 缩小
        return self.w_2(self.dropout(self.activation(self.w_1(x))))
```

---

## 4.4 残差连接（Residual Connection）：为什么需要"捷径"？

### 4.4.1 深度网络的退化问题

Transformer 通常有 6 层、12 层甚至几十层。按照常理，更多的层应该能学到更好的特征。但实践中发现：**网络太深时，性能反而会下降**。

这个现象在 2015 年由何恺明（Kaiming He）团队发现并命名为**"退化问题（Degradation Problem）"**。原因是：深层网络中，梯度在反向传播时要穿越太多层，容易**消失或爆炸**。

### 4.4.2 残差连接：给梯度修一条"高速公路"

何恺明团队在 ResNet 论文中提出的解决方案，简单到惊人：

$$\text{output} = F(x) + x$$

即：模块的输出 = 模块的变换结果 + 模块的原始输入。

**直觉理解**：残差连接相当于给信息修了一条不经过任何加工的"直达高速公路"。即使模块 F(x) 学得不好（甚至学成了 0），信息 x 也能原封不动地传下去。这就保证了"加深网络最差也不会比浅网络差"。

**对梯度的影响**：反向传播时，梯度可以沿着这条高速公路直接回传，不需经过中间层的层层变换。这彻底解决了深层网络的梯度消失问题。

```
正常路径（容易梯度消失）：
  输入 → 层1 → 层2 → 层3 → ... → 层12 → 输出
         ↑ 梯度要经过12层，逐层衰减

加了残差连接：
  输入 → 层1 → 层2 → 层3 → ... → 层12 → 输出
    |      ↑      ↑      ↑              ↑
    +------+------+------+----- ... -----+  ← 高速公路，梯度直达
```

### 4.4.3 Transformer 中残差连接的位置

在 Transformer 的每个子层（注意力 和 FFN）之后，都会加上残差连接：

```
子层输出 = LayerNorm(x + SubLayer(x))
```

---

## 4.5 层归一化（Layer Normalization）：为什么需要"拉回正轨"？

### 4.5.1 数值漂移的问题

想象每一层网络都对数据做一次变换。经过多层变换后，数据的数值范围可能会**越来越大**或**越来越小**。

**想象一个比方**：一个球从山顶滚下来。如果坡度不均匀，球可能在某个地方突然加速失控（数值爆炸），也可能陷入平地停住（数值消失）。

这种不可控的数值变化会让训练变得极其不稳定——同样的学习率，有时太大有时太小，模型无法平稳收敛。

### 4.5.2 Layer Norm 做了什么？

Layer Normalization 的操作很直观：**在每一层处理完之后，把数据拉回标准分布（均值=0，标准差=1）。**

$$\text{LayerNorm}(x) = \frac{x - \mu}{\sigma} \cdot \gamma + \beta$$

- $\mu, \sigma$：当前数据的均值和标准差
- $\gamma, \beta$：可学习的缩放和偏移参数

**相当于每一层结束后给选手"校准"一次**：不管你跑了多快或多慢，都把你的状态拉回标准线，然后下一层从标准状态重新开始。

### 4.5.3 为什么是 Layer Norm 而不是 Batch Norm？

在 Transformer 之前，图像网络常用 Batch Normalization（对一个 batch 内同一维度做归一化）。

但 NLP 任务中，每个句子的长度不同，batch 内的对齐是困难的。Layer Norm 对**单个样本的所有维度**做归一化，不依赖 batch 中的其他样本，更适合变长的序列数据。

---

## 4.6 堆叠起来：Transformer 编码器的完整结构

现在我们可以把所有零部件组装起来了。一个 Transformer **编码器层（Encoder Layer）**的完整流程：

> 📊 **张量视角（Tensor Shape）**：
> 很多人迷失在繁杂的公式中，其实只要记住一点：**不管里面怎么折腾，张量最外侧包装的形状（`[batch_size, seq_len, 512]`）自始至终绝对没有改变过**。这就为无限堆叠打下了坚实基础。

```mermaid
graph TD
    classDef tensor fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef sublayer fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;
    classDef norm fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;

    Input["输入立方体<br/>[batch, seq, 512]"]:::tensor
    
    subgraph "Encoder Layer N (深层网络积木)"
        MHA["多头注意力 (MHA)<br/>信息融合与交互"]:::sublayer
        Input --> MHA
        
        Add1((+))
        Input -->|原图直达 (Residual)| Add1
        MHA -->|"输出依然是 [batch, seq, 512]"| Add1
        
        Norm1["Layer Norm 1<br/>将 512 维度重新校准"]:::norm
        Add1 --> Norm1
        
        FFN["前馈网络 (FFN)<br/>512 → 2048 → 512"]:::sublayer
        Norm1 --> FFN
        
        Add2((+))
        Norm1 -->|原图直达 (Residual)| Add2
        FFN -->|"吐出 [batch, seq, 512]"| Add2
        
        Norm2["Layer Norm 2<br/>再次校准"]:::norm
        Add2 --> Norm2
    end
    
    Output["完美的输出立方体<br/>完全等长、等宽的 [batch, seq, 512]"]:::tensor
    Norm2 --> Output
    Output -->|"喂给下一层"| NextLayer["下一个 Encoder Layer N+1"]:::sublayer
```

### 💻 源码映射：如何组装这台汽车？

在这里，你会看到残差连接（`x + ...`）和层归一化（`LayerNorm`）究竟是怎么穿插在 MHA 和 FFN 之间的：

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # 1. Attention + 残差连接 + LayerNorm
        attn_out = self.self_attn(q=x, k=x, v=x, mask=mask)
        x = self.norm1(x + self.dropout1(attn_out)) # 高速公路 x + ...
        
        # 2. FFN + 残差连接 + LayerNorm
        ff_out = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_out))
        
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, num_layers):
        super(TransformerEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        # 堆叠 N 个 EncoderLayer
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff) for _ in range(num_layers)
        ])
        
    def forward(self, x, mask=None):
        x = self.embedding(x) * math.sqrt(512)
        x = self.pos_encoding(x)
        
        # 数据逐层流经 N 层网络
        for layer in self.layers:
            x = layer(x, mask)
            
        return x
```

**Why the code looks like this?**
- `nn.ModuleList` 是将各个积木拼接在一起的关键组件。由于每一层的形状进出口一模一样 (都是 `[batch_size, seq_len, d_model]`)，所以前一层的输出可以直接塞进下一层的输入，这就实现了深度的堆叠。
- 注意看 `x = self.norm1(x + ...)`，代码比伪代码更清晰：`+` 号就是不损失原语义的“捷径”，`norm` 则是防止数字越来越崩塌的“安全带”。

---

## 4.7 本章小结：零件与整体的关系

```
自注意力 (Self-Attention)
  → 让所有词两两通信，捕捉关系 → 解决"找关系"的核心需求

多头注意力 (Multi-Head)
  → 多个专家并行，捕捉不同类型的关系 → 解决"关系太复杂一个人搞不定"

位置编码 (Positional Encoding)
  → 补回被 Attention 丢掉的词序信息 → 解决"不知道词的先后顺序"

前馈网络 (FFN)
  → 对聚合的信息进行非线性深加工 → 解决"光搬运信息不够，还要消化"

残差连接 (Residual)
  → 梯度高速公路，防止深网络退化 → 解决"网络太深，梯度传不回来"

层归一化 (Layer Norm)
  → 稳定数值范围，加速训练收敛 → 解决"数据在层间漂移失控"
```

> 💡 **记忆要点**：Transformer 的每一个组件都不是随意添加的"装饰品"，而是为了**解决一个具体问题**而精心设计的工程方案。记住每个组件**解决的问题**，比记住组件本身更重要——因为"为什么"永远比"是什么"更不容易忘记。

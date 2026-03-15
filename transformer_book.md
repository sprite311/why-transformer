# 《大模型基石：Transformer核心原理与源码深度解析》

> **核心理念**：通俗易懂地讲解复杂的 Transformer 架构，通过深度的逻辑推导，把每一个知识点、公式、组件的**来源**（“Why”）讲清楚，并深度结合**PyTorch源码**，让没有深厚数学背景的工程师也能深刻理解并记忆。

## 📜 核心架构源码
本书的各个章节中嵌套了核心算子的代码剖析。完整的、带有详细中文注释的 Transformer 极简版 PyTorch 实现位于此处，可供对照学习：
- [`transformer_annotated.py`](./transformer_annotated.py)

---

## 📖 目录

### [第一章：缘起——为什么需要 Transformer？](chapter1_why_transformer.md)
- 语言理解的第一性原理——"找关系"
- RNN/LSTM 的三大致命缺陷（不能并行、长距离遗忘、训练慢）
- LSTM 的修补为何不彻底
- 催生 Transformer 的核心设计原则

### [第二章：破局——核心思想与注意力机制](chapter2_attention_mechanism.md)
- 《Attention Is All You Need》论文解读
- 注意力机制的历史来源（从 2014 年辅助工具到 2017 年核心引擎）
- 从人类认知理解"自动聚焦"
- Self-Attention vs Attention 的区别
- 从"按顺序读"到"看全局关系"的思维跃迁

### [第三章：解剖——计算逻辑与 QKV 模型](chapter3_qkv_computation.md)
- 词变向量（Word Embedding）的演化：编号 → One-Hot → 稠密嵌入
- QKV 解耦设计的信息检索起源
- 为什么不能直接用词向量算相似度
- 核心公式逐项拆解：$QK^T$、$\sqrt{d_k}$ 缩放、Softmax、加权融合
- 每一项的工程理由与数学源头

### [第四章：升华——从自注意力到完整架构](chapter4_full_architecture.md)
- 多头注意力（Multi-Head）：为什么一个专家不够
- 位置编码（Positional Encoding）：正弦/余弦函数的三层设计考量
- 前馈网络（FFN）：先升维再降维的精妙
- 残差连接（Residual）：何恺明的梯度高速公路
- 层归一化（Layer Norm）：为什么不用 Batch Norm
- 完整编码器结构图

### [第五章：统治——为何成为大模型基石？](chapter5_why_dominant.md)
- GPU 时代的天选之子——并行与硬件的完美契合
- Scaling Law（缩放定律）：为什么越大越强
- 涌现（Emergence）：量变引起质变
- BERT 与 GPT 的双重统治
- 从 NLP 到万物的通用性

### [第六章：未来——超越 Transformer 的架构前瞻](chapter6_future_beyond.md)
- $O(L^2)$ 复杂度瓶颈的本质
- Mamba/SSM：线性复杂度的状态空间模型
- Perceiver IO：潜变量压缩
- Hyena：长卷积替代注意力
- RetNet：训练并行、推理递推的双模式
- MoE（混合专家）：稀疏激活的知识扩展
- 融合式统一架构蓝图

---

> 💡 **阅读建议**：请按章节顺序阅读。每一章的设计都建立在前一章的"为什么"之上，形成一条完整的因果链条。理解了这条链条，整个 Transformer 架构就会像拼图一样自然地拼合在你的脑海中。

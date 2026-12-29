---
layout: ../../../layouts/PostLayout.astro
category: inference
title: 深入解析 MTP（Multi-Token Prediction）：从预训练目标到推理引擎的原生投机解码
description: 从跑推理引擎时第一次遇到 MTP 的直观困惑出发，顺着硬件瓶颈、DeepSeek-V3 串行因果架构与 SGLang / vLLM 的递归草稿验证实现，系统拆解 MTP 的原理与工程边界。
date: 2026-12-29
tags:
  - MTP
  - Speculative Decoding
  - 推理加速
  - DeepSeek-V3
---

今天在跑大模型推理引擎时，第一次注意到启动参数和日志里反复出现的 **MTP（Multi-Token Prediction，多 Token 预测）**。顺手查了一圈文档和配置（比如 SGLang 里的 `NEXTN` / `EAGLE`、vLLM 里的 `method: "mtp"`），心里立刻冒出三个非常具体的困惑：

> 1. 大语言模型本质上是自回归（Autoregressive）的，下一个词依赖上一个词，MTP 凭什么能“一次预测多个 token”？
> 2. 如果直接把多预测出来的 token 拼进输出，不会因为误差累积把生成质量搞崩吗？
> 3. 像 DeepSeek-V3 开源权重里其实只带了 **1 层** MTP 模块（深度 $D=1$），那推理引擎里配 `num_speculative_tokens = 3` 或 `4` 时，多出来的草稿 token 是从哪变出来的？

一开始我下意识以为 MTP 只是推理框架搞出来的某种启发式加速技巧，就像多加几个线性输出头同时猜词一样。但顺着 **GPU 硬件瓶颈 → 投机解码无损数学 → DeepSeek-V3 架构公式 → 推理引擎调度实现** 这条线一路拆下去后，我发现 MTP 其实是一次非常漂亮的 **训推协同设计（Training-Inference Co-design）**——它在预训练阶段改进了模型表征，又在推理阶段无缝化身成了零外挂成本的原生投机解码器。

这篇笔记按我自己把问题一个个拆通的顺序，把 MTP 的来龙去脉和推理引擎里的真实落地细节整理出来。

---

## 一、先回到第一性原理：为什么推理引擎这么渴望“一次多吐几个 token”？

想理解 MTP 在推理引擎里的价值，得先看清 LLM 推理最核心的硬件矛盾：**Prefill 是计算密集型（Compute-bound），而 Decode 是访存密集型（Memory-bound）。**

假设我们在跑一个大参数量的模型，处于 **Decode 阶段**，当前并发 Batch Size 为 $B$：
- 每生成一个新 token，GPU 都必须把**整份模型权重**（几百 GB 级别）从显存（HBM）搬运到片上缓存（SRAM），只为了和当前这 $B$ 个 token 的向量做一次极小的矩阵乘法。
- 当 $B$ 不够大时，算术强度（Arithmetic Intensity，即 $\text{FLOPs} / \text{Bytes}$）远低于 GPU 的算力/带宽比（Ridge Point）。结果就是：**Tensor Core 90% 的时间都在发呆，全程在等 HBM 搬权重。**

这引出了一个极其反直觉、却支撑了整个投机解码（Speculative Decoding）领域的系统事实：

> [!IMPORTANT]
> **在 Memory-bound 区间内，搬一次权重算 1 个 token，和搬一次权重并行算 $K+1$ 个 token，耗时几乎是一样的。**
> 因为时间大头全花在“从 HBM 读权重”上；只要 $B \times (K+1)$ 还没触碰到 GPU 的计算天花板，多塞进去的那 $K$ 个 token 几乎是在**白嫖空闲的 Tensor Core 算力**。

于是，**投机解码（Speculative Decoding）** 的核心思路就非常自然了：
1. **Draft（草稿）**：先用一个极轻量的机制，低成本地连续猜出未来 $K$ 个候选 token；
2. **Verify（验证）**：把这 $K$ 个候选 token 连同当前已确认的最后一个 token，一口气拼成长度为 $K+1$ 的小序列，塞进**主模型**做**一次**并行前向（就像做一次迷你 Prefill）；
3. **Accept / Reject（接收与拒绝）**：核对主模型算出的概率分布，把猜对的前缀全部收下，从第一个猜错的位置截断并由主模型修正。

如果一次验证平均能收下 2～3 个 token，而验证耗时几乎等于原来算 1 个 token 的耗时，解码速度就能直接翻倍。

那既然投机解码这么香，为什么以前在生产环境里落地的并不算多？因为**传统方案需要额外找一个同词表的“小草稿模型（Draft Model）”**：
- 很多旗舰模型根本没有同源同词表的小尺寸版本；
- 就算有，小模型和大模型在特定领域（代码、数学、推理链）的分布对齐不够好，猜对率（Acceptance Rate）一低，加速比瞬间缩水；
- 工程上还得在同一个集群里同时托管一大一小两套模型权重、两套并行切分和两套 KV Cache，运维复杂度直接拉满。

**MTP 解决的，正是“草稿能力能否直接长在主模型自己身上”的问题。**

---

## 二、MTP 到底是什么？从并行多头到 DeepSeek-V3 的串行因果链

回到模型架构本身。标准的语言模型预训练采用 **NTP（Next-Token Prediction）**：给前文 $t_{1:i}$，只预测下一个词 $t_{i+1}$，每个位置只产生 1 个 token 的交叉熵梯度。

**MTP（Multi-Token Prediction）** 则是在预训练阶段就要求模型：在每一个位置 $i$，不仅预测 $t_{i+1}$，还要同步预测更后面的 $t_{i+2}, \dots, t_{i+1+D}$。在发展路径上，它经历了两次非常关键的架构演进。

### 1. 早期方案：Meta 的并行独立预测头（Parallel Heads）

2024 年 Meta FAIR 的论文 *Better & Faster Large Language Models via Multi-token Prediction*（Gloeckle et al.）把 MTP 重新推回主流视野。它的做法相对直接：
- 共享同一个 Transformer 主干网络（Trunk），在位置 $i$ 算出隐状态 $h_i$；
- 在主干之上**并行**挂载 $n$ 个独立的轻量输出头（通常是独立的单层 Transformer + 共享的 Unembedding 矩阵）：Head 1 预测 $t_{i+1}$，Head 2 直接从同一个 $h_i$ 预测 $t_{i+2}$，以此类推。

这套设计虽然能提供更密集的训练信号，也能做自投机解码，但存在一个结构性的短板：**并行预测头之间彼此看不见对方。**

预测 $t_{i+2}$ 时，模型并不知道 $t_{i+1}$ 到底选了哪个词。在语言高熵处（比如写代码时变量名可以叫 `idx` 也可以叫 `pos`），$t_{i+1}$ 的选择强决定了 $t_{i+2}$ 该接什么。强行做条件独立预测，相当于在拟合边缘分布而非联合分布，这直接限制了深层预测头的准确率。

### 2. 现代主流：DeepSeek-V3 的串行因果链（Sequential Causal Chain）

真正把 MTP 推向工业级推理标配的，是 **DeepSeek-V3** 的串行化改造。它的核心洞察一句话就能说清：**既然语言本质上是因果链，那预测 $t_{i+k+1}$ 时，就必须把前一步的信息和 $t_{i+k}$ 的词嵌入明确喂进去。**

DeepSeek-V3 在主模型之外串联了 $D$ 个轻量级 MTP Module（训练与开源权重中典型深度为 $D=1$）。每个 MTP Module 内部只有 4 个组件：
- 共享主模型的 **Embedding 层** 与 **Output Head（LM Head）**（几乎不增加词表层显存）；
- 两个独立的归一化层（权重里通常叫 `hnorm` 和 `enorm`）；
- 一个降维线性投影矩阵 $M_k \in \mathbb{R}^{d \times 2d}$（权重里通常叫 `eh_proj`）；
- **单层 Transformer Block**（结构与主模型的一层一致，参数量仅为主模型的约 $1/L$）。

整条因果链路的数据流如下：

```mermaid
flowchart LR
    subgraph Main["Main Model (L 层 Transformer)"]
        E0["Emb(t_i)"] --> TB0["Main Transformer Layers"]
        TB0 --> H0["h_i^(0)"]
        H0 --> HEAD0["Shared LM Head"]
        HEAD0 --> P1["P(t_{i+1})"]
    end

    subgraph MTP1["MTP Module k=1 (1 层 Transformer)"]
        E1["Emb(t_{i+1})"] --> EN1["RMSNorm (enorm)"]
        H0 --> HN1["RMSNorm (hnorm)"]
        EN1 --> CAT1["Concat + Linear M_1 (eh_proj)"]
        HN1 --> CAT1
        CAT1 --> HP1["h'_i^(1)"]
        HP1 --> TB1["Transformer Block 1"]
        TB1 --> H1["h_i^(1)"]
        H1 --> HEAD1["Shared LM Head"]
        HEAD1 --> P2["P(t_{i+2})"]
    end

    subgraph MTP2["MTP Module k=2 (若 D >= 2)"]
        E2["Emb(t_{i+2})"] --> EN2["RMSNorm"]
        H1 --> HN2["RMSNorm"]
        EN2 --> CAT2["Concat + Linear M_2"]
        HN2 --> CAT2
        CAT2 --> TB2["Transformer Block 2"]
        TB2 --> P3["P(t_{i+3})"]
    end
```

用公式把第 $k$ 个 MTP Module 在位置 $i$ 上的计算写出来，非常干净：

1. **特征融合与投影**：把上一级输出的隐状态 $h_i^{(k-1)}$（当 $k=1$ 时就是主模型最后一层的输出 $h_i^{(0)}$）和未来第 $k$ 个 token 的词嵌入 $\text{Emb}(t_{i+k})$ 分别做 RMSNorm，沿隐藏维拼接成 $2d$ 维向量，再经线性矩阵 $M_k \in \mathbb{R}^{d \times 2d}$ 压回 $d$ 维：

$$h_i^{\prime (k)} = M_k \Big[ \text{RMSNorm}\big(h_i^{(k-1)}\big) \mathbin{\Vert} \text{RMSNorm}\big(\text{Emb}(t_{i+k})\big) \Big]$$

2. **单层因果注意力**：将整条序列的融合表示 $h_{1:T-k}^{\prime (k)}$ 送入第 $k$ 个单层 Transformer Block，算出新的隐状态：

$$h_{1:T-k}^{(k)} = \text{TRM}_k\big(h_{1:T-k}^{\prime (k)}\big)$$

3. **共享输出头预测**：复用主模型的 `OutHead` 得到预测分布 $P_{i+k+1}^{(k)}$，与真实标签 $t_{i+k+1}$ 计算交叉熵：

$$P_{i+k+1}^{(k)} = \text{OutHead}\big(h_i^{(k)}\big), \qquad \mathcal{L}_{\text{MTP}}^k = -\frac{1}{T} \sum_{i=2+k}^{T+1} \log P_i^{(k)}[t_i]$$

4. **总辅助损失**：对所有 $D$ 个深度求均值并乘上权重系数 $\lambda$（DeepSeek-V3 训练前 10T token 取 $\lambda = 0.3$，后 4.8T token 降至 $\lambda = 0.1$），加到主模型的 NTP 损失上联合反向传播：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{NTP}} + \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}_{\text{MTP}}^k$$

> [!NOTE]
> **为什么这叫“一鱼两吃”？**
> - **训练侧收益**：因为训练时真值序列 $t_{1:T}$ 全都在手里（Teacher Forcing），MTP 模块可以沿序列维完全并行前向，几乎不拖慢吞吐；同时它迫使主干隐状态 $h_i^{(0)}$ 不仅要编码“下一个词”，还得提前规划“再往后几个词的语义结构”，让模型哪怕**推理时完全扔掉 MTP 层**，在代码、数学和综合基准上也能直接涨点。
> - **推理侧收益**：MTP 模块是从预训练第一天起就和主干一起联合优化的，共享同一套 Embedding 和 LM Head，天然对齐主模型分布。DeepSeek-V3 论文报告其单步 MTP 预测在各类评估集上的 **Top-1 接受率高达 85%～90%**。

把两种 MTP 范式放到一张表里对比，差异一目了然：

| 对比维度 | Meta (Gloeckle et al., 2024) | DeepSeek-V3 Sequential MTP |
| :--- | :--- | :--- |
| **结构形态** | 从主干分叉出 $n$ 个**并行独立**预测头 | 在主干后串联 $D$ 个**串行**单层模块 |
| **因果依赖** | 预测 $t_{i+2}$ 时看不到 $t_{i+1}$，破坏因果链 | 显式拼接 $h_i^{(k-1)}$ 与 $\text{Emb}(t_{i+k})$，保留完整因果链 |
| **词表层复用** | 共享 Embedding 与 Unembedding | 共享 Embedding 与 `LM Head`，额外参数极小 |
| **高熵场景准确率** | 随步长增加衰减较快 | 严格遵循条件分布，首步接受率可达 85%–90% |
| **推理复用方式** | 一次出 $n$ 个并行候选 | 天然兼容自回归递归草稿与树状验证（EAGLE 管线） |

---

## 三、MTP 在推理引擎里到底是怎么跑起来的？

看懂了模型结构，现在回到我最初的第二个和第三个困惑：
1. **推理引擎怎么保证加了 MTP 之后，生成质量和不开 MTP 完全一样？**
2. **DeepSeek-V3 权重里只有 1 层 MTP（$D=1$），引擎怎么做到一次猜 3～4 个 token？**

### 1. 不是“直接信它”，而是嵌进无损的 Draft-Verify 循环

推理引擎**绝对不会**把 MTP 模块预测出来的 token 直接当最终结果吐给用户——那样的话，相当于拿 1 层小 Transformer 替 61 层大模型做决策，生成质量一定会掉。

真正发生的事情是：**MTP 模块只负责打草稿（Draft），主模型负责一次性并行批改（Verify）。**

```mermaid
flowchart TD
    A["主模型上一步已确认 token t_n 与隐状态 h_{n-1}^(0)"] --> B["Draft 阶段: MTP 单层模块递归跑 K 步, 生成候选 d_1, d_2, ..., d_K"]
    B --> C["Verify 阶段: 主模型一次并行前向 [t_n, d_1, ..., d_K], 拿到 K+1 组真实分布 p_1 ... p_{K+1}"]
    C --> D["Accept / Reject: 逐位置比对草稿分布 q 与主模型分布 p"]
    D --> E{"全部 K 个草稿都接受?"}
    E -->|"是"| F["额外白赚第 K+1 个 Bonus Token! 共推进 K+1 个 token"]
    E -->|"否 (第 m 个被拒)"| G["保留前 m-1 个 + 从修正分布采样第 m 个, 共推进 m 个 token"]
    F --> H["更新 / 回滚主模型与 MTP 的 KV Cache, 进入下一轮"]
    G --> H
```

这里最核心的是**无损保证（Lossless Speculative Sampling）**：
- **贪心解码（Greedy，$T=0$）**：逻辑极简，逐位核对 `d_j == argmax(p_j)`。只要匹配就接收，遇到第一个不匹配就换成主模型的 `argmax(p_j)` 并截断后面全部草稿。输出和不开 MTP 逐比特一致。
- **随机采样（$T > 0$）**：采用经典的拒绝采样（Rejection Sampling）准则。假设第 $j$ 步草稿模型给出的概率分布为 $q_j(\cdot)$，采样出草稿 token $x = d_j$，而主模型验证给出的真实概率分布为 $p_j(\cdot)$：
  1. 以概率 $\min\!\left(1, \frac{p_j(x)}{q_j(x)}\right)$ **接受** $x$（如果主模型觉得这个词比草稿模型给的概率更高，则 100% 接受；如果更低，则按比值概率接受，避免过采样）；
  2. 如果被**拒绝**，则丢弃 $d_j$ 及其之后的所有草稿，改为从修正后的残差分布中重采样一个 token 作为第 $j$ 步的最终输出：
     $$p'_j(w) = \text{norm}\!\Big(\max\big(0,\ p_j(w) - q_j(w)\big)\Big)$$
  3. 如果 $K$ 个草稿全部通过验证，主模型算出来的第 $K+1$ 个位置的分布 $p_{K+1}$ 可以直接再采出一个 **Bonus Token**。

可以很简单地验证，一个词 $w$ 最终被输出的概率等于“被草稿采到且通过接受”加上“草稿被拒后由残差分布补采”，两者相加**严格等于 $p_j(w)$**：

$$P(\text{output} = w) = q_j(w)\min\!\left(1, \frac{p_j(w)}{q_j(w)}\right) + \big(1 - \beta\big) \cdot \frac{\max(0, p_j(w) - q_j(w))}{1 - \beta} = \min\big(p_j(w), q_j(w)\big) + \max\big(0, p_j(w) - q_j(w)\big) = p_j(w)$$

其中 $\beta = \sum_u \min(p_j(u), q_j(u))$ 是整体接受概率。也就是说，**开启 MTP 投机解码在数学上与原生主模型完全同分布，不损一分一毫的模型能力。**

### 2. 只有 1 层 MTP（$D=1$），怎么猜出 3～4 个 token？——递归自回归草稿

这是我今天看引擎启动命令时觉得最巧妙的工程细节。

以 SGLang 和 vLLM 启动 DeepSeek-V3 MTP 为例，常见配置长这样：

```bash
# vLLM 开启原生 MTP，一次投机 3 个 token
vllm serve deepseek-ai/DeepSeek-V3 \
  --tensor-parallel-size 8 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'

# SGLang 中基于 EAGLE / NEXTN 管线复用单层 MTP 做多步递归草稿
python3 -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3 \
  --tp 8 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4
```

问题来了：DeepSeek-V3 开源权重里明明只有一个 `MTP Module 1`（$D=1$），怎么就能走 `num_steps = 3` 猜出 3 个草稿 token（加上当前已确认 token 共送 4 个 token 去 Verify）？

答案是 **把这 1 层 MTP 模块当成一个微型自回归模型，自己递归调用自己（Multi-step Recursive Drafting）**：

- **Draft Step 1**：拿主模型刚算出的隐状态 $h_t^{(0)}$，拼上刚确认的 token 嵌入 $\text{Emb}(t_{t+1})$，过一次 MTP 层，产出新隐状态 $h_{t+1}^{(\text{mtp})}$ 和第 1 个草稿词 $d_1$（对应 $t_{t+2}$）；
- **Draft Step 2**：把**上一步 MTP 自己输出的隐状态** $h_{t+1}^{(\text{mtp})}$，拼上刚猜出来的 $\text{Emb}(d_1)$，**再次塞进同一个 MTP 层**，产出 $h_{t+2}^{(\text{mtp})}$ 和第 2 个草稿词 $d_2$（对应 $t_{t+3}$）；
- **Draft Step 3**：同理，拿 $h_{t+2}^{(\text{mtp})}$ 和 $\text{Emb}(d_2)$ 再跑一次，产出 $d_3$。

> [!TIP]
> **为什么步数不能无脑设很大（比如设成 10）？**
> 1. **隐状态分布漂移**：这层 MTP 在训练时只见过主模型送来的干净隐状态 $h^{(0)}$；从第 2 步起，输入变成 MTP 自己迭代出来的隐状态 $h^{(\text{mtp})}$，再加上前面草稿本身有概率猜错，每多递归一步，边际接受率都会下降。
> 2. **串行开销累积**：$K$ 步递归草稿本身是**串行**的（虽然每步只有 1 层），步数太多会导致草稿阶段和 Verify 阶段的计算双双变重。
> 实践里，把 `num_speculative_tokens` 设在 **1～3**（或者配合 `topk > 1` 构造一棵很小的 EAGLE 候选树做 Tree Attention 验证）通常是甜点区。

### 3. 推理引擎里藏着的 4 个硬核工程细节

把上面的逻辑真正写进 SGLang 或 vLLM，远不是加个 `for` 循环那么简单，至少要啃下四个系统细节：

1. **双套 KV Cache 与回滚机制**
   主模型和 MTP 单层模块都包含 Self-Attention，因此都维护各自的 KV Cache（好在 MTP 只有 1 层，显存开销不到主模型的 2%）。在 Verify 阶段，主模型一口气为 $K+1$ 个位置写入了 KV；一旦第 $m$ 个草稿被拒绝，调度器必须立刻把主模型 KV 的逻辑序列长度回退到接受点，回收多余的 Page/Slot。同时，对于被接受的那些 token，下一轮开始前还必须把主模型在 Verify 阶段新产出的真实隐状态和 token 补灌给 MTP 层以保持其 KV Cache 同步。
2. **CUDA Graph 静态捕获**
   Decode 阶段单步耗时极短，如果 Draft 3 步 + Verify 1 步全靠 Python 逐算子下发，CPU Launch Overhead 就能把投机加速吃掉一大半。像 SGLang 和 vLLM 会把固定形状的 Draft Step 和固定验证宽度（如 `num_draft_tokens = 4`）的 Target Verify 分别捕获进 **CUDA Graph**，将整套草稿-验证循环压到极低的调度延迟。
3. **与 MoE（Mixture-of-Experts）的微妙交互**
   DeepSeek-V3 是 671B 总参、37B 激活的大 MoE 模型。在单 token Decode 时，一个请求每个 MoE 层只路由到 Top-8 个专家；但 Verify 一次并行送进 4 个 token 时，这 4 个 token 往往会路由到**不同的专家组合**，导致每层实际需要从 HBM 读取的专家权重份数变多！这也是为什么 MoE 模型开 MTP 时，`num_draft_tokens` 对 Verify 耗时的敏感度远高于同激活参数量的 Dense 模型。
4. **把整套运行时浓缩成 45 行伪代码**

```python
def mtp_speculative_decode_step(
    target_model,
    mtp_layer,
    last_token_id: int,      # 上一轮主模型已确认的最后 1 个 token (t_n)
    last_hidden: Tensor,     # 上一轮主模型输出给 t_n 的隐状态 h_{n-1}^(0)
    num_steps: int,          # 递归草稿步数 K (例如 3)
):
    # ==================== 1. Draft: 单层 MTP 递归猜 K 个词 ====================
    draft_tokens = []
    draft_probs = []
    cur_token, cur_hidden = last_token_id, last_hidden

    for _ in range(num_steps):
        # 融合隐状态与 token embedding: M_1 [RMSNorm(h) || RMSNorm(Emb(t))]
        emb = target_model.embed_tokens(cur_token)
        fused = mtp_layer.eh_proj(
            torch.cat([mtp_layer.hnorm(cur_hidden), mtp_layer.enorm(emb)], dim=-1)
        )
        # 单层 Transformer 前向 (更新 MTP 自身的 KV Cache)
        cur_hidden = mtp_layer.transformer_block(fused, use_mtp_kv_cache=True)
        # 复用主模型的共享 LM Head
        logits = target_model.lm_head(cur_hidden)
        q_dist = softmax_with_sampling_params(logits)
        next_draft = sample(q_dist)

        draft_tokens.append(next_draft)
        draft_probs.append(q_dist)
        cur_token = next_draft

    # ==================== 2. Verify: 主模型一次性并行前向 K+1 个位置 ====================
    # 输入序列: [t_n, d_1, d_2, ..., d_K]，只搬运一次主模型权重！
    verify_input = [last_token_id] + draft_tokens
    target_hiddens, target_logits = target_model.forward_verify(
        verify_input, use_main_kv_cache=True
    )  # 输出长度 K+1

    # ==================== 3. Accept / Reject: 无损拒绝采样 ====================
    accepted_tokens = []
    for j in range(num_steps):
        p_dist = softmax_with_sampling_params(target_logits[j])
        q_dist = draft_probs[j]
        tok = draft_tokens[j]

        if random_uniform() < min(1.0, p_dist[tok] / (q_dist[tok] + 1e-12)):
            accepted_tokens.append(tok)
        else:
            # 第 j 个草稿被拒: 从残差分布 norm(max(0, p - q)) 采样修正 token 并终止
            residual = torch.clamp(p_dist - q_dist, min=0.0)
            residual = residual / residual.sum()
            accepted_tokens.append(sample(residual))
            break
    else:
        # 全部 K 个草稿均通过 -> 白赚第 K+1 个位置的 Bonus Token!
        bonus_dist = softmax_with_sampling_params(target_logits[num_steps])
        accepted_tokens.append(sample(bonus_dist))

    # ==================== 4. 回滚未接受位置的 KV Cache 并准备下一轮状态 ====================
    num_accepted = len(accepted_tokens)  # 范围 [1, num_steps + 1]
    target_model.rollback_kv_cache(keep_delta=num_accepted)
    mtp_layer.sync_and_rollback_kv_cache(keep_delta=num_accepted)

    # 返回本轮确认的新 token，以及最后一个有效位置的主模型隐状态
    next_last_hidden = target_hiddens[num_accepted - 1]
    return accepted_tokens, next_last_hidden
```

---

## 四、横向视野：MTP 与 Small Draft / Medusa / EAGLE 殊途同归

如果把近几年推理引擎里常见的投机解码方案排成一张对照表，你会发现一个非常有意思的架构收敛趋势：

| 方案 | 接入时机 | 输入特征 | 因果链完整性 | 额外参数 / 运维成本 | 典型接受率与表现 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **独立小草稿模型**<br>(Draft Model) | 独立训练 / 现成小模型 | 仅 token ID 序列 | 完整 | 高（需同词表模型 + 双模型托管） | 中等，极度依赖大小模型分布对齐 |
| **Medusa** | 后训练外挂多组 MLP Head | 仅主干最后一层隐状态 $h$ | 缺失（并行独立预测） | 极低（若干线性/残差头） | 中低，深层步数准确率掉得快 |
| **EAGLE / EAGLE-2 / EAGLE-3** | **后训练**冻结主干，单独训 1 层草稿头 | 主干特征 $h$ + 下一步 `Emb(t)` | 完整（特征级自回归 + 树搜索） | 低（1 层 Transformer，需额外后训练） | 极高，通用性最强 |
| **原生 MTP**<br>(DeepSeek-V3 等) | **预训练原生联合训练** | 主干特征 $h$ + 下一步 `Emb(t)` | 完整（串行因果链） | **部署零额外训练成本**（权重自带） | 极高，且反哺主模型本身能力 |

看到最后两行，就能彻底明白为什么 SGLang 里甚至能直接用 `--speculative-algorithm EAGLE` 来跑 DeepSeek-V3 的 MTP 权重了：

**EAGLE 和 DeepSeek-V3 MTP 在计算图上几乎是同一个东西！** 两者都是把“主模型最后一层隐状态 $h$”和“下一步 token 的 Embedding”拼起来投影，过 1 层轻量 Transformer，再复用主模型的共享 `LM Head`。区别只在于：
- EAGLE 是在模型训完之后，由推理侧“补课”冻结主干训出来的一层草稿头；
- MTP 是模型厂商在预训练第一天就把这一层焊进训练图里，顺便把主模型训得更强，出厂自带“原厂 EAGLE”。

---

## 五、性能边界：MTP 什么时候赚，什么时候反而变慢？

任何推理优化都不是无条件白赚的。用一个简单的耗时公式，就能把 MTP 的收益边界看得清清楚楚。

记普通单 token 解码一次前向耗时为 $T_{\text{base}}$；开启 MTP 后，草稿 $K$ 步总耗时为 $T_{\text{draft}}(K)$，主模型并行验证 $K+1$ 个 token 耗时为 $T_{\text{verify}}(K+1)$，平均每轮成功推进的 token 数（含修正/Bonus token，满足 $1 \le \tau \le K+1$）为 $\tau$，则净加速比为：

$$\text{Speedup} = \frac{\tau \cdot T_{\text{base}}}{T_{\text{draft}}(K) + T_{\text{verify}}(K+1)}$$

顺着分子和分母拆一下，就知道上线压测时该盯哪三个变量：

1. **看分母 $T_{\text{verify}}(K+1)$ —— 并发 Batch Size 决定了你在不在 Memory-bound 区间**
   - **低并发 / 延迟敏感场景（如单用户代码补全、低并发 Agent 串行思考）**：GPU 带宽极度闲置，$T_{\text{verify}}(K+1) \approx T_{\text{base}}$ 且 $T_{\text{draft}} \ll T_{\text{base}}$。只要平均每轮接受 $\tau \approx 2.0$，就能轻松拿到 **1.4× – 1.8×** 的真实单流加速。
   - **高并发 / 大 Batch 吞吐场景**：假设当前 Batch Size 已经把 GPU 算力喂满进入 Compute-bound，此时再把每个请求的验证长度乘上 $K+1$，总 FLOPs 线性膨胀，$T_{\text{verify}}(K+1)$ 会被明显拉长（MoE 模型还会因为激活更多专家雪上加霜）。一旦分母膨胀幅度超过分子 $\tau$，开启 MTP 反而会导致 **吞吐下降、TPOT 变差**。
2. **看分子 $\tau$ —— 任务分布的确定性（熵）决定了接受率**
   - **高收益任务**：代码生成、SQL / JSON 结构化输出、文档摘要、长思维链里的套路化推理——局部上下文高度可预测，MTP 首步接受率经常冲到 85%–90%+，$\tau$ 非常可观。
   - **低收益任务**：高 Temperature 创意写作、发散头脑风暴——词表分布很平，草稿频频猜错被拒，$\tau$ 逼近 1，几乎白烧 Draft 和 Verify 的额外算力。
3. **看 $T_{\text{draft}}(K)$ —— 草稿步数 $K$ 的甜点区**
   - $K$ 越大，理论上 $\tau$ 上限越高，但受限于单层 MTP 递归漂移，边际增益递减，而串行草稿耗时和无效 Verify 计算线性增长。工程上一般需要按目标 Batch Size 和业务数据分布实测 $K \in \{1, 2, 3\}$ 的 TPOT / Throughput 帕累托曲线，甚至在推理引擎里做**按当前并发度动态开关投机解码**。

---

## 六、回头复盘：从最初的疑惑到工程真相

把今天从偶遇参数到拆完原理的认知变化收束成一张表，留给自己以后调优推理引擎时速查：

| 最初的疑惑 / 直觉 | 背后的真实技术与工程逻辑 |
| :--- | :--- |
| MTP 是打破自回归、并行吐词的黑魔法？ | 不是。现代 MTP（DeepSeek-V3）依然是**严格串行因果链**，只是把多步预测前置到了预训练里，并在推理时作为草稿头工作。 |
| 一次出多个 token 会不会把输出质量搞崩？ | 不会。推理引擎把 MTP 放进 **Draft + Target Parallel Verify + 拒绝采样** 框架里，在数学上保证与原生主模型**严格同分布无损**。 |
| 权重里只有 1 层 MTP（$D=1$），怎么猜 3～4 个词？ | 推理引擎把这 1 层 MTP 自己输出的隐状态和草稿词**递归回灌**给自己（与 EAGLE 管线同构），跑多步产出草稿链或草稿树。 |
| 开了 MTP 是不是任何场景下都能提速？ | 不是。它的本质是用**富余的 Compute 换稀缺的 HBM 带宽**；低并发/低熵任务收益巨大，高并发 Compute-bound 或高熵任务可能负优化。 |

回头看，MTP 最打动我的地方，并不只是“推理又快了 1.5 倍”这个数字，而是它背后的架构思维转变：**过去是模型团队埋头训完权重，推理团队再去苦哈哈找小模型、训外挂草稿头做加速；而 MTP 证明了，只要在预训练目标里多往前看一步，模型既能学得更聪明，又能把推理引擎最渴求的投机能力直接“出厂内置”。** 随着越来越多新一代基座模型原生带上 MTP 模块，它大概率会像 GQA 和 FlashAttention 一样，从选配技巧变成大模型基础设施的默认底座。

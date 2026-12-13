---
layout: ../../../layouts/PostLayout.astro
category: rl-infra
title: Megatron-LM 5D 并行（TP / SP / PP / CP / EP）切分方式与通信量公式全解
description: 系统梳理 Megatron-LM / Megatron-Core 中 TP、SP、PP、CP、EP 五维并行的切分方式、通信位置、精确通信量推导与硬件拓扑映射。
date: 2026-12-13
---

本文系统梳理 Megatron-LM（及 Megatron-Core）中 **TP、SP、PP、CP、EP** 五种并行维度的**切分方式、通信位置、精确通信量公式推导**以及**混合并行下的工程部署映射**。

---

## 0. 符号约定与集合通信基础公式

### 0.1 符号约定

| 符号 | 含义 | 说明 |
| :--- | :--- | :--- |
| $b$ | micro-batch size | 微批大小 |
| $s$ | sequence length | 完整序列长度 |
| $h$ | hidden size | 隐藏层维度 |
| $h_{\text{ffn}}$ | FFN intermediate size | MLP 中间维度（注意：TP/SP 通信量与 $h_{\text{ffn}}$ 无关） |
| $n_h, n_{kv}$ | Query 头数 / KV 头数 | 单头维度 $d_h = h / n_h$ |
| $h_{kv}$ | KV 隐藏维度 | $h_{kv} = n_{kv} \cdot d_h = h \cdot \frac{n_{kv}}{n_h}$（MHA 时 $h_{kv}=h$，GQA 时 $h_{kv} \ll h$） |
| $L$ | Transformer 总层数 | 每 PP stage 负责 $L/p$ 层 |
| $E, k$ | MoE 专家总数 / Top-$k$ | 每个 token 路由激活的专家数 |
| $t, p, c, e$ | TP / PP / CP / EP 并行度 | SP 复用 TP 通信组，并行度同为 $t$ |
| $v$ | Virtual Pipeline Stage 数 | 标准 1F1B 时 $v=1$，Interleaved 1F1B 时 $v > 1$ |
| $t_{\text{ep}}$ | Expert TP（ETP）并行度 | MoE 专家内部的张量并行度，推荐 $t_{\text{ep}}=1$ |

* **数据精度假设**：下文公式均默认激活值与激活梯度采用 **BF16 / FP16（每元素 2 Bytes）**；若使用 FP8 或 FP32，将字节系数 $2$ 按比例替换即可。

### 0.2 集合通信单卡流量口径（Bus Bandwidth 视角）

在全双工网络（NVLink / InfiniBand / RoCE）与 Ring 算法下，对 $N$ 张卡执行集合通信，**单卡实际跨卡发送量（等于接收量，用于估算通信时间 $T = \text{Volume} / \text{BusBW}$）**为：

| 通信原语 | 语义说明 | 单卡单向通信量（Bytes） |
| :--- | :--- | :--- |
| **All-Reduce (AR)** | 每卡输入输出均为大小 $V$ 的张量（等价于 RS + AG） | $2 \frac{N-1}{N} V$ |
| **All-Gather (AG)** | 每卡初始持有 $V/N$，聚合后每卡获得完整 $V$ | $\frac{N-1}{N} V$ |
| **Reduce-Scatter (RS)** | 每卡输入完整 $V$，归约并切分后每卡获得 $V/N$ | $\frac{N-1}{N} V$ |
| **All-to-All (A2A)** | 每卡总数据 $V$ 均匀发给 $N$ 卡（本卡保留 $V/N$） | $\frac{N-1}{N} V$ |
| **P2P (Send / Recv)** | 点对点发送大小 $V$ 的张量 | $V$ |

---

## 1. TP（Tensor Parallelism，张量并行）

### 1.1 切分方式

TP 对 Transformer 内部的线性层权重做 1D 矩阵切分（以 PyTorch $Y = X W^T$ 为例），保证激活函数和 Softmax 处无需通信：

1. **MLP 子层**：
   - 第一个线性层 $W_1$：**按列切分（`ColumnParallelLinear`）**，切分输出维，每卡输出宽度 $h_{\text{ffn}}/t$。GeLU / SwiGLU 逐元素计算，**无通信**。
   - 第二个线性层 $W_2$：**按行切分（`RowParallelLinear`）**，切分输入维，每卡输入宽度 $h_{\text{ffn}}/t$。各卡算出局部和后，通过 **All-Reduce** 求和还原完整输出。
2. **Self-Attention 子层**：
   - $W_Q, W_K, W_V$：**按列切分**（按 Attention Head 切分，每卡负责 $n_h / t$ 个 Query 头；GQA 下若 $t > n_{kv}$ 需复制 KV heads）。Attention 核心计算各头独立，**无通信**。
   - 输出投影 $W_O$：**按行切分**，最后通过 **All-Reduce** 求和。
3. **非并行区域（LayerNorm / Dropout / Residual）**：纯 TP 下每张卡保存完整 $(b, s, h)$ 激活并重复计算。
4. **Embedding 与 LM Head**：沿词表维切分（Vocab Parallel）。Embedding Lookup 后做 1 次 All-Reduce；LM Head 配合 Vocab Parallel Cross-Entropy 仅通信极小标量（局部 max / sum_exp / target logit），通信量可忽略。

### 1.2 通信位置（共轭算子 f 与 g）

Megatron-LM 用一对共轭算子抽象 TP 通信：
* 算子 $f$（并行块入口）：前向 **Identity**，反向 **All-Reduce**
* 算子 $g$（并行块出口）：前向 **All-Reduce**，反向 **Identity**

```mermaid
flowchart LR
    X["X: (b, s, h)"] --> F1["f (Fwd: Id / Bwd: AR)"]
    F1 --> QKV["QKV (ColParallel) + Attn"]
    QKV --> O["W_O (RowParallel)"]
    O --> G1["g (Fwd: AR / Bwd: Id)"]
    G1 --> RES1["Dropout + Residual + LN"]
    RES1 --> F2["f (Fwd: Id / Bwd: AR)"]
    F2 --> FC1["W_1 (ColParallel) + SwiGLU"]
    FC1 --> FC2["W_2 (RowParallel)"]
    FC2 --> G2["g (Fwd: AR / Bwd: Id)"]
    G2 --> RES2["Dropout + Residual"]
```

单层通信次数（1 Fwd + 1 Bwd）：
* **前向**：2 次 All-Reduce（Attention 后 1 次 + MLP 后 1 次）
* **反向**：2 次 All-Reduce（MLP 入口 1 次 + Attention 入口 1 次）
* **单层合计**：**4 次 All-Reduce**

### 1.3 通信量公式（单层、单卡、单 micro-batch）

单份完整激活张量大小为 $V = 2 b s h \text{ Bytes}$：

$$C_{\text{TP, layer}} = 4 \times 2 \frac{t-1}{t} (2 b s h) = 16 b s h \frac{t-1}{t} \text{ Bytes}$$

> **工程补充**：
> * **与 $h_{\text{ffn}}$ 无关**：通信均发生在归约回隐藏维 $h$ 的边界处。
> * **激活重算影响**：
>   - **Full Recomputation（全量重算）**：反向重跑整层前向，额外增加 2 次 All-Reduce，单层共 6 次 All-Reduce，公式变为 $24 b s h \frac{t-1}{t} \text{ Bytes}$。
>   - **Selective Recomputation（选择性重算，仅重算 Attention 核心）**：不重算线性层，**无额外 TP 通信**。
> * **叠加 CP ($c$) 时**：每张 CP 卡仅持有 $s/c$ 长度的序列，公式变为 $\frac{16 b s h}{c} \frac{t-1}{t} \text{ Bytes}$。

---

## 2. SP（Sequence Parallelism，序列并行）

### 2.1 切分方式

纯 TP 下，LayerNorm、Dropout 与 Residual 区域仍保存完整 $(b, s, h)$ 激活显存。SP **复用 TP 通信组（并行度同为 $t$）**，将每层划分为两类交替区域：

* **SP 区域**（LayerNorm、Dropout、Residual Add）：沿**序列维度 $s$** 切分，每卡仅保存 $(b, s/t, h)$ 的激活，显存降至 $1/t$。
* **TP 区域**（Attention、MLP 线性层）：沿 **Hidden / Head 维度**切分，计算时需要完整序列 $s$。

### 2.2 通信位置（All-Reduce 拆解为 AG + RS）

SP 将纯 TP 的每次 All-Reduce 拆分为进入 TP 区的 **All-Gather** 与离开 TP 区的 **Reduce-Scatter**：

* **SP $\to$ TP 边界（$g_{\text{SP}}$）**：前向 **All-Gather**（拼回完整 $s$），反向 **Reduce-Scatter**（归约梯度并切回 $s/t$）。
* **TP $\to$ SP 边界（$\bar{g}_{\text{SP}}$）**：前向 **Reduce-Scatter**（对 `RowParallel` 输出求和并按序列切为 $s/t$），反向 **All-Gather**（将梯度拼回完整 $s$）。

```mermaid
flowchart LR
    X["X: (b, s/t, h) [SP]"] --> LN1["LN [SP]"]
    LN1 --> AG1["Fwd: AG / Bwd: RS"]
    AG1 --> ATTN["Attention [TP]"]
    ATTN --> RS1["Fwd: RS / Bwd: AG"]
    RS1 --> RES1["Dropout + Residual + LN [SP]"]
    RES1 --> AG2["Fwd: AG / Bwd: RS"]
    AG2 --> MLP["MLP [TP]"]
    MLP --> RS2["Fwd: RS / Bwd: AG"]
    RS2 --> RES2["Dropout + Residual [SP]"]
```

单层通信次数（1 Fwd + 1 Bwd）：
* **前向**：2 次 All-Gather + 2 次 Reduce-Scatter
* **反向**：2 次 Reduce-Scatter + 2 次 All-Gather
* **单层合计**：**4 次 All-Gather + 4 次 Reduce-Scatter**

### 2.3 通信量公式（单层、单卡、单 micro-batch）

每次 AG 和 RS 的完整张量大小均为 $V = 2 b s h \text{ Bytes}$：

$$C_{\text{TP+SP, layer}} = (4 + 4) \times \frac{t-1}{t} (2 b s h) = 16 b s h \frac{t-1}{t} \text{ Bytes}$$

> **核心结论**：
> 1. **总通信量与纯 TP 严格相等**（$1\text{ AG} + 1\text{ RS} = 1\text{ All-Reduce}$），但非 TP 区域激活显存与计算均降至 $1/t$。
> 2. **更利于通信计算重叠**：Megatron-Core 支持开启 `--tp-comm-overlap`，将 AG 与 `ColumnParallelLinear` GEMM、RS 与 `RowParallelLinear` GEMM 分块流水重叠。
> 3. LayerNorm 权重梯度在反向末尾需在 SP 组内做 1 次 All-Reduce，参数量仅 $O(h)$，通信量可忽略。
> 4. 叠加 CP ($c$) 时，公式同样缩放 $1/c$：$\frac{16 b s h}{c} \frac{t-1}{t} \text{ Bytes}$。

---

## 3. PP（Pipeline Parallelism，流水线并行）

### 3.1 切分与调度方式

按层数将 $L$ 层切分到 $p$ 个 stage（每卡负责 $L/p$ 层）：

* **标准 1F1B（$v = 1$）**：每个 stage 持有连续 $L/p$ 层，流水线气泡率约为 $\frac{p-1}{m + p - 1}$（$m$ 为 micro-batch 数）。
* **Interleaved 1F1B（虚拟阶段数 $v > 1$）**：每张卡持有 $v$ 个不连续的 model chunk（每 chunk 含 $L/(pv)$ 层），气泡率降至 $\frac{p-1}{v m + p - 1}$，但 P2P 通信次数放大 $v$ 倍。

```mermaid
flowchart LR
    S0["Stage 0 (Layers 0..L/p-1)"] -- "Fwd Send (Act)" --> S1["Stage 1"]
    S1 -- "Fwd Send (Act)" --> S2["Stage ..."]
    S2 -- "Fwd Send (Act)" --> S3["Stage p-1"]
    S3 -. "Bwd Send (Grad)" .-> S2
    S2 -. "Bwd Send (Grad)" .-> S1
    S1 -. "Bwd Send (Grad)" .-> S0
```

### 3.2 通信位置与公式（单卡、单 micro-batch，中间 stage）

相邻 stage 边界通过 **P2P Send/Recv** 传输激活（前向）与激活梯度（反向）：

1. **未开启 SP / scatter-gather 时**：
   - 前向发 1 次 $(b, s, h)$，反向发 1 次 $(b, s, h)$：
     $$C_{\text{PP, micro-batch}} = 2 \times (2 b s h) = 4 b s h \text{ Bytes}$$
2. **开启 SP（或默认 `--scatter-gather-tensors-in-pipeline`）并叠加 CP ($c$) 时**：
   - Stage 边界处于 SP 区域，每张 TP 卡仅持有本地 $(b, \frac{s}{c t}, h)$ 分片，与下一 stage 的对应 TP rank 点对点直传，通信量缩小 $c \cdot t$ 倍：
     $$C_{\text{PP, micro-batch}} = 2 \times \frac{2 b s h}{c t} = \frac{4 b s h}{c t} \text{ Bytes}$$
3. **开启 Interleaved 1F1B（虚拟阶段数 $v$）**：
   - 每个 micro-batch 需穿越本卡的 $v$ 个 chunk：
     $$C_{\text{PP-interleaved, micro-batch}} = \frac{4 v b s h}{c t} \text{ Bytes}$$

> **工程特性**：
> * 首尾 stage 仅有一侧通信，流量减半；整个 global batch 含 $m$ 个 micro-batch，总流量乘 $m$。
> * PP 通信量**不随层数 $L$ 增长**，是 5D 并行中流量最小的维度，最适合跨机互联。

---

## 4. CP（Context Parallelism，上下文并行）

### 4.1 切分方式

长上下文（128K / 1M）下，SP 会在进入 Attention 前 All-Gather 完整序列 $s$，导致 Attention 激活显存爆炸。CP 将**全网络（包含 Attention）**的序列维 $s$ 切分为 $c$ 份，每卡始终处理 $s/c$ 个 token：

* **非 Attention 模块**（LayerNorm、MLP、QKV 投影）：完全在 $s/c$ 上本地独立计算，**零 CP 通信**。
* **Zig-Zag（首尾对称）负载均衡**：因 Causal Mask 为下三角矩阵，顺序切分会导致前面 rank 计算量极小、后面 rank 计算量极大。Megatron-LM 将序列分为 $2c$ 块，Rank $i$ 负责第 $i$ 块和第 $2c-1-i$ 块，使所有 rank 的 Attention FLOPs 严格均衡。
* **与 TP + SP 共存时**：SP 区域每卡持有 $s/(c t)$，Attention / TP 区域每卡持有 $s/c$。

### 4.2 通信方式与公式（单层、单卡、单 micro-batch）

Megatron-Core 支持 `p2p`（Ring Attention，默认）、`all_gather`、`a2a`（Ulysses）以及混合模式 `a2a+p2p`。

#### 模式 A：Ring Attention（`p2p`，Megatron 默认） / All-Gather KV

每张卡固定持有本地 $Q_i$，仅在环上轮转通信 $K, V$（反向额外轮转归约 $dK, dV$）：

```mermaid
flowchart LR
    R0["CP Rank 0 (本地 Q_0)"] -- "Send K, V (Bwd: + dK, dV)" --> R1["CP Rank 1 (本地 Q_1)"]
    R1 -- "Send K, V (Bwd: + dK, dV)" --> R2["CP Rank 2 (本地 Q_2)"]
    R2 -- "Send K, V (Bwd: + dK, dV)" --> R3["CP Rank 3 (本地 Q_3)"]
    R3 -- "Send K, V (Bwd: + dK, dV)" --> R0
```

* 单卡本地一份 $(K, V)$ 的大小（计入 GQA 维度 $h_{kv}$ 与 TP 切分 $t$，假设 $t \le n_{kv}$）：
  $$V_{KV,\text{local}} = 2\text{ (K和V)} \times 2\text{ B} \times b \cdot \frac{s}{c} \cdot \frac{h_{kv}}{t} = \frac{4 b s h_{kv}}{c t} \text{ Bytes}$$
* **前向**：环形传递 $c-1$ 步（每步异步 P2P 传输下一块 $K, V$，与当前块 FlashAttention 计算重叠）：
  $$C_{\text{CP, fwd}} = (c - 1) \cdot V_{KV,\text{local}} = \frac{4 b s h_{kv}}{t} \cdot \frac{c-1}{c} \text{ Bytes}$$
  *(采用全量 All-Gather KV 时通信量与此相同。)*
* **反向**：由于长上下文无法缓存全量 KV，反向需沿环**重传 $c-1$ 步 $K, V$**（用于重算 Attention score），同时沿环**传递 $c-1$ 步 $dK, dV$** 归约回属主卡（等价于 1 次 AG + 1 次 RS），为前向的 2 倍：
  $$C_{\text{CP, bwd}} = 2 \cdot \frac{4 b s h_{kv}}{t} \cdot \frac{c-1}{c} = \frac{8 b s h_{kv}}{t} \cdot \frac{c-1}{c} \text{ Bytes}$$
* **单层合计（1 Fwd + 1 Bwd）**：
  $$C_{\text{CP-Ring, layer}} = \frac{12 b s h_{kv}}{t} \cdot \frac{c-1}{c} \text{ Bytes}$$

> **GQA 红利**：Ring CP 仅通信 $K, V$，通信量正比于 $h_{kv}$ 而非 $h$。当 GQA 比例为 8:1（$h_{kv}=h/8$）时，CP 通信量直接下降 **8 倍**；且随序列变长，Attention 计算按 $O(s^2)$ 增长而通信按 $O(s)$ 增长，长序列下通信极易被计算完全掩盖。

#### 模式 B：Ulysses（`a2a`，序列维 ↔ Head 维转置）

前向对 $Q, K, V$ 做 All-to-All（拼全序列、切分 Head 维），Attention 后对 $O$ 做 All-to-All 换回序列切分；反向对称执行 4 次 All-to-All：

$$C_{\text{CP-Ulysses, layer}} = \frac{8 b s (h + h_{kv})}{c t} \cdot \frac{c-1}{c} \text{ Bytes}$$

* **对比**：Ulysses 通信量多了 $1/c$ 因子，在 MHA 或中等序列长度下流量更低；但受限于 $c \cdot t \le n_{kv}$（GQA 头数不足时必须复制 KV heads），因此超大规模 GQA 训练通常采用 Ring CP 或 Hybrid（`a2a+p2p`）。

---

## 5. EP（Expert Parallelism，专家并行 — MoE）

### 5.1 切分方式

将 MoE 层的 $E$ 个专家均匀切分到 $e$ 张 EP 卡上，每卡持有 $E/e$ 个专家。Attention 层照常执行 TP + SP + CP + DP。

Megatron-Core 将 MoE 的并行网格与 Attention 解耦，引入独立的专家张量并行度 **ETP ($t_{\text{ep}}$)**，满足：
$$\text{DP} \times \text{CP} \times \text{TP} = \text{EDP} \times \text{CP} \times \text{EP} \times \text{ETP}$$

* **主流推荐配置（`ETP = 1` + Attention 开启 `TP + SP` + `AlltoAllTokenDispatcher`）**：
  - 进入 MoE 前处于 SP 区域，每张卡持有互不重复的本地 token 数：
    $$N_{\text{tok}} = \frac{b s}{c t}$$
    *(若不开 SP/CP，则 $N_{\text{tok}} = b s$。)*
  - Router 在本地为每个 token 选出 Top-$k$ 个专家，随后通过 **All-to-All** 完成跨卡分发（Dispatch）与回收（Combine）。

### 5.2 通信位置（标准 Dropless All-to-All，`ETP = 1`）

```mermaid
flowchart LR
    IN["SP Tokens: N_tok"] --> RTR["Local Router (Top-k)"]
    RTR --> A2A1["Dispatch All-to-All (Fwd) / Combine Bwd"]
    A2A1 --> EXP["Local Experts MLP (E/e experts, ETP=1)"]
    EXP --> A2A2["Combine All-to-All (Fwd) / Dispatch Bwd"]
    A2A2 --> OUT["Weighted Sum -> SP Tokens: N_tok"]
```

单 MoE 层通信次数（1 Fwd + 1 Bwd）：
* **前向**：1 次 Dispatch All-to-All + 1 次 Combine All-to-All = **2 次 All-to-All**
* **反向**：1 次 Combine 反向（梯度 Dispatch）+ 1 次 Dispatch 反向（梯度 Combine）= **2 次 All-to-All**
* **单 MoE 层合计**：**4 次 All-to-All**

### 5.3 通信量公式（单 MoE 层、单卡、单 micro-batch）

在负载均衡（无 token drop）假设下，单卡进入 MoE 层的 token 数为 $N_{\text{tok}}$，Top-$k$ 路由后每卡需发送 $k \cdot N_{\text{tok}}$ 份 token 表示，单次 All-to-All 的数据量 $V_{\text{EP}} = 2 k N_{\text{tok}} h \text{ Bytes}$，其中平均 $\frac{e-1}{e}$ 发往其他 EP rank：

$$C_{\text{EP, layer}} = 4 \times \frac{e-1}{e} \cdot (2 k N_{\text{tok}} h) = 8 k N_{\text{tok}} h \frac{e-1}{e} \text{ Bytes}$$

代入开启 SP + CP 时的 $N_{\text{tok}} = \frac{b s}{c t}$：

$$C_{\text{EP, layer}} = \frac{8 k b s h}{c t} \cdot \frac{e-1}{e} \text{ Bytes}$$

> **关键工程细节**：
> 1. **为何推荐 `ETP = 1`？**
>    若设置 `ETP > 1`（例如 `ETP = t`），token 经 EP All-to-All 到达后，在专家 MLP 内部还需执行 ETP 的 All-Gather / Reduce-Scatter；由于此时每卡承载的 token 数已被 Top-$k$ 放大了 $k$ 倍，专家内部 ETP 通信量会膨胀为稠密 MLP 的 **$k$ 倍**（$\frac{8 k b s h}{c}\frac{t_{\text{ep}}-1}{t_{\text{ep}}}$）。设为 `ETP = 1` 则彻底消除 MoE 层的 TP 通信，整个 Transformer 层的 TP/SP 通信量直接减半（仅剩 Attention 子层的 $\frac{8 b s h}{c}\frac{t-1}{t}$）。
> 2. **同卡 / 同节点多专家去重（Deduplication）**：
>    当一个 token 命中的多个专家位于同一远程 EP rank（或同一节点）时，Megatron-Core / DeepEP 可只传 1 份并在接收端展开，使实际跨卡流量略低于理论上限 $k\frac{e-1}{e}$。
> 3. **MoE 单层总激活通信量（`ETP = 1`）**：
>    $$C_{\text{MoE-layer, total}} = \underbrace{\frac{8 b s h}{c} \frac{t-1}{t}}_{\text{Attention TP+SP}} + \underbrace{\frac{12 b s h_{kv}}{t} \frac{c-1}{c}}_{\text{Attention CP (Ring)}} + \underbrace{\frac{8 k b s h}{c t} \frac{e-1}{e}}_{\text{MoE EP}}$$

---

## 6. 5D 并行全景总览与工程选型

### 6.1 通信量总表（BF16 = 2 Bytes，无全量重算，单卡单向发送量 = 接收量）

| 并行维度 | 切分对象 | 通信原语 | 1 Fwd + 1 Bwd 通信次数 | 单卡通信量公式（Bytes） | 统计粒度 | 典型部署层级 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TP** | Attention/MLP 权重 | All-Reduce | 4 次 AR | $\frac{16 b s h}{c} \cdot \frac{t-1}{t}$ | 单层（稠密） | **机内**（NVLink） |
| **SP** | LN/Dropout 序列维 | AG + RS | 4 次 AG + 4 次 RS | $\frac{16 b s h}{c} \cdot \frac{t-1}{t}$ *(含 TP)* | 单层（稠密） | **机内**（复用 TP 组） |
| **PP** | Transformer 层数 $L$ | P2P Send/Recv | $2v$ Send + $2v$ Recv | $\frac{4 v b s h}{c t}$ *(开启 SP)* | 单 micro-batch | **机间**（IB / RoCE） |
| **CP** *(Ring)* | 全网络序列维 $s$ | Ring P2P / AG+RS | Fwd 1 轮 KV；Bwd 1 轮 KV + 1 轮 dKV | $\frac{12 b s h_{kv}}{t} \cdot \frac{c-1}{c}$ | 单层 | 机内优先，长序列 GQA 可**跨机** |
| **CP** *(Ulysses)* | 序列维 $\leftrightarrow$ 头数维 | All-to-All | 8 次 A2A *(Q,K,V,O 及梯度)* | $\frac{8 b s (h + h_{kv})}{c t} \cdot \frac{c-1}{c}$ | 单层 | 机内为主，受 $c t \le n_{kv}$ 约束 |
| **EP** *(ETP=1)* | MoE 专家数 $E$ | All-to-All | 4 次 A2A *(2 Dispatch + 2 Combine)* | $\frac{8 k b s h}{c t} \cdot \frac{e-1}{e}$ | 单 MoE 层 | 机内最优，大 $E$ 需**跨机**（重带宽） |

### 6.2 典型算例：直观感受数量级差异

设一个典型 **GQA 70B 级别模型**单微批训练配置：$b=1, s=8192, h=8192, h_{kv}=1024$（8:1 GQA），$L=80$；采用 $t=8, p=8\text{ }(v=1), c=2$（每卡负责 $L/p = 10$ 层）：

* **TP + SP（10 层总计）**：
  $$10 \times \frac{16 \times 1 \times 8192 \times 8192}{2} \times \frac{7}{8} = \mathbf{4.375\text{ GiB}}\text{ (约 }4.70\text{ GB)}$$
* **CP（Ring，10 层总计）**：
  $$10 \times \frac{12 \times 1 \times 8192 \times 1024}{8} \times \frac{1}{2} = \mathbf{60\text{ MiB}}\text{ (约 }62.9\text{ MB)}$$
* **PP（1 个 stage 边界，开启 SP）**：
  $$\frac{4 \times 1 \times 8192 \times 8192}{2 \times 8} = \mathbf{16\text{ MiB}}\text{ (约 }16.8\text{ MB)}$$
* **若换为 MoE（设 $k=8, e=16, t_{\text{ep}}=1$，10 层 EP 总计）**：
  $$10 \times \frac{8 \times 8 \times 1 \times 8192 \times 8192}{2 \times 8} \times \frac{15}{16} \approx \mathbf{2.34\text{ GiB}}\text{ (约 }2.52\text{ GB)}$$

### 6.3 硬件拓扑映射原则

1. **TP / SP $\to$ 严格机内（NVLink）**：单阶段流量在 GB 级别，且串行依赖强，必须依赖机内高带宽低延迟互联（通常 $t \le 8$）。
2. **PP $\to$ 最优先跨机（IB / RoCE）**：单 micro-batch 流量仅十余 MB，比 TP 小 **2~3 个数量级**，跨机通信开销极低。
3. **CP $\to$ 机内优先，长序列 + GQA 可跨机**：GQA 下流量比 TP 低一个数量级以上，且 Ring Attention 计算/通信比随序列长度 $s$ 线性提升，超长上下文时跨机也能近乎完全 overlap。
4. **EP $\to$ 优先机内，大专家数跨机时需专项优化**：当 Top-$k$ 较大（如 $k=8$）时，EP All-to-All 流量与 TP 同量级且呈全互联流量模式；跨机部署时通常需配合 **节点受限路由（Node-Limited Routing）**、**分层 All-to-All（如 DeepEP）** 以及 **双流计算通信重叠（DualPipe / 1F1B-Overlap）** 来掩盖 IB 延迟。

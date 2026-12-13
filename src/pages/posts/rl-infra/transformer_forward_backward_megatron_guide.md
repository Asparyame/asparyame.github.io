---
layout: ../../../layouts/PostLayout.astro
category: rl-infra
title: 单个 Transformer 层的前向、反向计算与 Megatron 并行通信全解
description: 系统梳理现代 Pre-Norm Decoder 层的前反向公式，以及 Megatron TP / SP 的共轭通信、显存与重叠优化机制。
date: 2026-12-12
---

本教程以现代主流 LLM（Llama / Qwen / DeepSeek 等）采用的 **Pre-Norm Decoder Layer（RMSNorm + GQA/RoPE + SwiGLU）** 为对象，系统梳理单层 Transformer 内部的：

1. **前向计算（Forward）**
2. **反向传播（Backward）**
3. **对应的 Megatron 张量并行（TP）与序列并行（SP）通信、显存与重叠优化机制**

---

## 一、架构全景与基础约定

### 1. 单层结构与并行数据流（TP + SP 模式）

一个现代 Transformer Decoder 层由 **Self-Attention 子层** 和 **SwiGLU MLP 子层** 串联组成，每个子层外层包裹 **Pre-Norm + 残差连接（Residual）**。

```mermaid
flowchart TD
    X["输入 X: shape (S/T, H)"] --> N1["Input RMSNorm (SP 区域)"]
    X --> ADD1["Residual Add 1"]
    N1 --> AG1["All-Gather (前向) / Reduce-Scatter (反向)"]
    AG1 --> QKV["linear_qkv (ColumnParallel, 切 dim=0)"]
    QKV --> ATTN["RoPE + FlashAttention (卡内零通信)"]
    ATTN --> OPROJ["linear_proj (RowParallel, 切 dim=1)"]
    OPROJ --> RS1["Reduce-Scatter (前向) / All-Gather (反向)"]
    RS1 --> ADD1
    ADD1 --> XMID["X_mid: shape (S/T, H)"]
    XMID --> N2["Post-Attn RMSNorm (SP 区域)"]
    XMID --> ADD2["Residual Add 2"]
    N2 --> AG2["All-Gather (前向) / Reduce-Scatter (反向)"]
    AG2 --> FC1["linear_fc1 Gate/Up 融合 (ColumnParallel, 切 dim=0)"]
    FC1 --> SWI["SwiGLU 门控激活 (卡内零通信)"]
    SWI --> FC2["linear_fc2 Down (RowParallel, 切 dim=1)"]
    FC2 --> RS2["Reduce-Scatter (前向) / All-Gather (反向)"]
    RS2 --> ADD2
    ADD2 --> XOUT["输出 X_out: shape (S/T, H)"]
```

### 2. 符号与维度约定

为书写简洁，将 Batch 维度合并进 Token 维度（Megatron 内部实际布局通常为 `[S, B, H]`）：

* $S$：序列长度（Token 数）
* $H$：隐藏维度（`hidden_size`）
* $F$：MLP 中间维度（`ffn_hidden_size`）
* $n_q, n_{kv}, d$：Query 头数、KV 头数、单头维度（通常 $n_q \cdot d = H$）
* $T$：张量并行度（`TP` size）
* **PyTorch 线性层约定**：$Y = X W^T$，权重形状为 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$
  * **列并行（`ColumnParallelLinear`）**：切分输出维度 $\rightarrow$ 切权重的 **`dim=0`**
  * **行并行（`RowParallelLinear`）**：切分输入维度 $\rightarrow$ 切权重的 **`dim=1`**

---

## 二、两个贯穿全文的核心基石

在展开每一层之前，先记牢这两条底层规则，后面所有公式与通信过程都是它们的直接推论。

### 基石 1：线性层反向传播三件套（`dgrad` 与 `wgrad`）

对于任意线性层 $Y = X W^T$，已知上游传回的损失梯度 $\nabla_Y = \frac{\partial L}{\partial Y}$，反向传播必须计算两个矩阵乘法：

1. **输入激活梯度（`dgrad`）**——继续向浅层传播：
   $$\nabla_X = \nabla_Y W$$
2. **权重参数梯度（`wgrad`）**——留给优化器更新参数：
   $$\nabla_W = \nabla_Y^T X$$

> [!NOTE]
> 这解释了训练中的两个核心事实：
> 1. 反向传播的 GEMM 计算量约是前向的 **2 倍**（前向 1 次 GEMM，反向 `dgrad` + `wgrad` 共 2 次 GEMM）；
> 2. 前向传播时必须把线性层的输入激活 $X$ 缓存在显存中，否则反向无法计算 `wgrad`。

### 基石 2：Megatron TP / SP 的前反向通信对偶表

Megatron 使用成对的共轭通信算子（$f, g$ 以及序列并行版本 $\bar{f}, \bar{g}$）将计算与通信解耦：

| 并行位置 | 模式 | 前向通信（Forward） | 反向通信（Backward） | 作用解释 |
| :--- | :--- | :--- | :--- | :--- |
| **`ColumnParallel` 入口** (`linear_qkv`, `linear_fc1`) | **纯 TP** | 无通信（Identity） | **`All-Reduce`** | 前向各卡读相同 $X$；反向汇总各卡对 $X$ 的局部梯度 |
| **`RowParallel` 出口** (`linear_proj`, `linear_fc2`) | **纯 TP** | **`All-Reduce`** | 无通信（Identity） | 前向汇总各卡部分和；反向各卡直接读相同上游梯度 |
| **`ColumnParallel` 入口** | **TP + SP** | **`All-Gather`** | **`Reduce-Scatter`** | 前向拼出完整序列 $S$；反向求和并切回 $S/T$ |
| **`RowParallel` 出口** | **TP + SP** | **`Reduce-Scatter`** | **`All-Gather`** | 前向求和并切回 $S/T$；反向拼出完整上游梯度 $S$ |

> [!TIP]
> 一次 `All-Reduce` 的通信字节量正好等于 `Reduce-Scatter + All-Gather`。因此 **开启 SP（Sequence Parallel）不会增加任何总通信量**，却能将 RMSNorm、Residual、Dropout 等非 TP 区域的激活显存降低为原来的 $1/T$。

---

## 三、子层一：Self-Attention 的前向、反向与并行过程

### 1. Input RMSNorm

* **前向计算**：
  $$X_1 = \text{RMSNorm}(X) = \frac{X}{\sqrt{\frac{1}{H}\sum_{j=1}^H X_{:,j}^2 + \epsilon}} \odot \gamma_1$$
* **反向计算**：根据上游传回的 $\nabla_{X_1}$，计算对输入 $X$ 的梯度 $\nabla_X^{\text{attn}}$ 与对缩放参数 $\gamma_1$ 的梯度 $\nabla_{\gamma_1}$。
* **对应并行**：
  * **纯 TP**：每张卡保存完整 $[S, H]$，各自重复计算（显存与算力冗余）。
  * **TP + SP**：输入 $X$ 已按序列维切分为 $[S/T, H]$，每张卡仅计算自己那 $1/T$ 长度的 RMSNorm。
  * *工程细节*：在 SP 下，每张卡仅看到 $S/T$ 个 Token，算出的 $\nabla_{\gamma_1}$ 是部分梯度，Megatron 会在优化器步进前对所有 LayerNorm 参数梯度做一次极小通信量的跨 TP `All-Reduce`。

### 2. QKV 融合投影（`ColumnParallelLinear`，按 `dim=0` 切分）

* **前向**：
  * **入口通信**：纯 TP 无通信；**TP + SP 执行 `All-Gather`**，将 $[S/T, H]$ 拼回完整的 $X_1 \in \mathbb{R}^{S \times H}$。
  * **卡内计算**：每张卡 $i$ 用本地按 KV Group 交错切分好的权重 $W_{\text{qkv}, i}$，一次 GEMM 算出本地的 $(n_{kv}/T)$ 组完整头：
    $$[Q_i, K_i, V_i] = X_1 W_{\text{qkv}, i}^T$$
* **反向**：
  * **卡内计算**：给定上游传回的本地 $\nabla_{\text{qkv}, i} = [\nabla_{Q_i}, \nabla_{K_i}, \nabla_{V_i}]$，每张卡独立计算：
    * 局部输入梯度（`dgrad`）：$\nabla_{X_1}^{(i)} = \nabla_{\text{qkv}, i} W_{\text{qkv}, i}$
    * 本地权重梯度（`wgrad`）：$\nabla_{W_{\text{qkv}, i}} = \nabla_{\text{qkv}, i}^T X_1$（完全卡内计算，无通信）
  * **出口通信**：
    * 纯 TP：对所有卡的 $\nabla_{X_1}^{(i)}$ 做 **`All-Reduce (SUM)`** 得到完整 $\nabla_{X_1}$。
    * **TP + SP**：对 $\nabla_{X_1}^{(i)}$ 做 **`Reduce-Scatter (SUM)`**，求和并按序列维切分回 $[S/T, H]$ 传给 RMSNorm 反向。

### 3. RoPE + GQA Attention（完全卡内零通信）

由于每个注意力头的 Q、K、V 均完整落在同一张 TP 卡上，此步骤**没有任何 TP 通信**：

* **前向**：
  1. 旋转位置编码：$Q'_i = \text{RoPE}(Q_i),\; K'_i = \text{RoPE}(K_i)$
  2. 缩放点积注意力（实际由 FlashAttention 融合完成）：
     $$P_i = \text{Softmax}\left(\frac{Q'_i K_i'^T}{\sqrt{d}} + M_{\text{causal}}\right), \qquad O_i = P_i V_i$$
* **反向**：
  1. FlashAttention 反向利用前向保存的 $Q'_i, K'_i, V_i, O_i$ 和 LogSumExp 统计量 $L_i$，**在片上 SRAM 内分块重算 $P_i$**（避免把 $O(S^2)$ 大小的注意力矩阵存进 HBM 显存），直接算出 $\nabla_{V_i}, \nabla_{Q'_i}, \nabla_{K'_i}$。
  2. 对于 GQA（每 $g = n_q / n_{kv}$ 个 Q 共享 1 个 K/V），将同组广播过的 K/V 梯度在组内累加。
  3. 经过逆向 RoPE（旋转 $-\theta$）还原为 $\nabla_{Q_i}, \nabla_{K_i}$。

### 4. Output 投影 `o_proj`（`RowParallelLinear`，按 `dim=1` 切分）+ 残差连接

* **前向**：
  * **卡内计算**：每张卡 $i$ 用本地 $O_i \in \mathbb{R}^{S \times (H/T)}$ 乘以本地切分权重 $W_{o, i} \in \mathbb{R}^{H \times (H/T)}$，得到部分和：
    $$Y_{\text{attn}}^{(i)} = O_i W_{o, i}^T \in \mathbb{R}^{S \times H}$$
  * **出口通信**：
    * 纯 TP：执行 **`All-Reduce (SUM)`** 得到完整 $Y_{\text{attn}} = \sum_i Y_{\text{attn}}^{(i)}$。
    * **TP + SP**：执行 **`Reduce-Scatter (SUM)`**，直接得到按序列切分好的 $Y_{\text{attn}}^{\text{shard}} \in \mathbb{R}^{(S/T) \times H}$。
  * **残差连接**：$X_{\text{mid}} = X + Y_{\text{attn}}$（若存在 bias，必须在通信汇总之后再加一次，避免被重复加 $T$ 次）。
* **反向**：
  * **残差分流**：上游传来的 $\nabla_{X_{\text{mid}}}$ 直接复制为两路——一路沿跳连直达输入端（$\nabla_X^{\text{res}} = \nabla_{X_{\text{mid}}}$），另一路进入 `o_proj`。
  * **入口通信**：纯 TP 无通信；**TP + SP 执行 `All-Gather`**，将 $[S/T, H]$ 的梯度拼回完整的 $\nabla_{Y_{\text{attn}}} \in \mathbb{R}^{S \times H}$。
  * **卡内计算**：每张卡 $i$ 独立算：
    * `dgrad`：$\nabla_{O_i} = \nabla_{Y_{\text{attn}}} W_{o, i} \in \mathbb{R}^{S \times (H/T)}$（传回 FlashAttention 反向）
    * `wgrad`：$\nabla_{W_{o, i}} = \nabla_{Y_{\text{attn}}}^T O_i \in \mathbb{R}^{H \times (H/T)}$

---

## 四、子层二：SwiGLU MLP 的前向、反向与并行过程

MLP 子层与 Attention 子层的并行结构**完全对称**。

### 1. Post-Attention RMSNorm

* **前向**：$X_2 = \text{RMSNorm}(X_{\text{mid}})$（SP 下各卡独立算 $[S/T, H]$）。
* **反向**：接收来自 `fc1` 反向传回的 $\nabla_{X_2}$，计算 $\nabla_{X_{\text{mid}}}^{\text{mlp}}$ 与 $\nabla_{\gamma_2}$，并与残差梯度汇合：
  $$\nabla_{X_{\text{mid}}} = \nabla_{X_{\text{mid}}}^{\text{res}} + \nabla_{X_{\text{mid}}}^{\text{mlp}}$$

### 2. Gate/Up 融合投影 `linear_fc1`（`ColumnParallelLinear`，先切再合）

* **前向**：
  * **入口通信**：纯 TP 无通信；**TP + SP 执行 `All-Gather`**，恢复完整的 $X_2 \in \mathbb{R}^{S \times H}$。
  * **卡内计算**：每张卡 $i$ 用本地合并权重 $W_{\text{fc1}, i} = [W_{g, i};\; W_{u, i}]$ 一次 GEMM 算出配对的 Gate 与 Up：
    $$Z_i = X_2 W_{\text{fc1}, i}^T = [G_i,\; U_i] \in \mathbb{R}^{S \times (2F/T)}$$
* **反向**：
  * **卡内计算**：每张卡由上游拼回的 $\nabla_{Z_i} = [\nabla_{G_i}, \nabla_{U_i}]$ 计算：
    * 局部 `dgrad`：$\nabla_{X_2}^{(i)} = \nabla_{Z_i} W_{\text{fc1}, i}$
    * 本地 `wgrad`：$\nabla_{W_{\text{fc1}, i}} = \nabla_{Z_i}^T X_2$
  * **出口通信**：纯 TP 对 $\nabla_{X_2}^{(i)}$ 做 **`All-Reduce`**；**TP + SP 做 `Reduce-Scatter`** 传给 Norm2。

### 3. SwiGLU 门控激活（完全卡内零通信）

* **前向**：将 $Z_i$ 沿最后一维对半切出 $G_i, U_i \in \mathbb{R}^{S \times (F/T)}$，逐元素计算：
  $$A_i = \text{SiLU}(G_i) \odot U_i, \qquad \text{其中 } \text{SiLU}(g) = g \cdot \sigma(g)$$
* **反向**：给定上游 $\nabla_{A_i} \in \mathbb{R}^{S \times (F/T)}$，逐元素求导：
  $$\nabla_{U_i} = \nabla_{A_i} \odot \text{SiLU}(G_i)$$
  $$\nabla_{G_i} = \nabla_{A_i} \odot U_i \odot \sigma(G_i)\Big(1 + G_i\big(1 - \sigma(G_i)\big)\Big)$$
  再沿最后一维拼回 $\nabla_{Z_i} = [\nabla_{G_i}, \nabla_{U_i}]$。

### 4. Down 投影 `linear_fc2`（`RowParallelLinear`，按 `dim=1` 切分）+ 残差连接

* **前向**：
  * **卡内计算**：每张卡算部分和 $Y_{\text{mlp}}^{(i)} = A_i W_{d, i}^T \in \mathbb{R}^{S \times H}$。
  * **出口通信**：纯 TP 执行 **`All-Reduce`**；**TP + SP 执行 `Reduce-Scatter`** 得到 $[S/T, H]$。
  * **残差连接**：$X_{\text{out}} = X_{\text{mid}} + Y_{\text{mlp}}$。
* **反向**：
  * **残差分流**：$\nabla_{X_{\text{out}}}$ 一路直连 $\nabla_{X_{\text{mid}}}^{\text{res}}$，一路进入 `fc2`。
  * **入口通信**：纯 TP 无通信；**TP + SP 先做 `All-Gather`** 拼回完整的 $\nabla_{Y_{\text{mlp}}} \in \mathbb{R}^{S \times H}$。
  * **卡内计算**：卡内独立算 `dgrad` $\nabla_{A_i} = \nabla_{Y_{\text{mlp}}} W_{d, i}$ 与 `wgrad` $\nabla_{W_{d, i}} = \nabla_{Y_{\text{mlp}}}^T A_i$。

---

## 五、全流程总览表与通信账本

### 1. 单层 Transformer 完整步骤速查（TP + SP 模式）

| 阶段 | 模块 | 算子内激活形状 | 前向通信 | 反向通信 | 反向需缓存的前向激活 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `Input RMSNorm` | $[S/T, H]$ | — | — | $X$、方差倒数 `rstd` |
| 2 | `linear_qkv` (ColPar) | $[S, H] \to [S, \frac{(n_q+2n_{kv})d}{T}]$ | 入口 **All-Gather** | 出口 **Reduce-Scatter** | $X_1$ *(算 wgrad 用)* |
| 3 | `RoPE + FlashAttn` | $[S, \frac{n_q d}{T}]$ | — | — | $Q'_i, K'_i, V_i, O_i, L_i$ |
| 4 | `linear_proj` (RowPar) | $[S, \frac{H}{T}] \to [S/T, H]$ | 出口 **Reduce-Scatter** | 入口 **All-Gather** | $O_i$ *(算 wgrad 用)* |
| 5 | `Residual Add 1` | $[S/T, H]$ | — | — | — |
| 6 | `Post-Attn RMSNorm` | $[S/T, H]$ | — | — | $X_{\text{mid}}$、方差倒数 `rstd` |
| 7 | `linear_fc1` (ColPar) | $[S, H] \to [S, \frac{2F}{T}]$ | 入口 **All-Gather** | 出口 **Reduce-Scatter** | $X_2$ *(算 wgrad 用)* |
| 8 | `SwiGLU` | $[S, \frac{2F}{T}] \to [S, \frac{F}{T}]$ | — | — | $G_i, U_i$ |
| 9 | `linear_fc2` (RowPar) | $[S, \frac{F}{T}] \to [S/T, H]$ | 出口 **Reduce-Scatter** | 入口 **All-Gather** | $A_i$ *(算 wgrad 用)* |
| 10 | `Residual Add 2` | $[S/T, H]$ | — | — | — |

### 2. 单层核心通信账本

* **纯 TP**：前向 `2 × All-Reduce` + 反向 `2 × All-Reduce` = **4 次 All-Reduce / 层**。
* **TP + SP**：前向 `2 × AG + 2 × RS` + 反向 `2 × AG + 2 × RS` = **4 次 AG + 4 次 RS / 层**（总通信量与纯 TP 完全相等，显存大幅下降）。

---

## 六、三个决定吞吐上限的工程核心优化

### 1. 反向传播的通信-计算重叠（`dgrad` / `wgrad` Overlap）

在 `ColumnParallelLinear`（`linear_qkv`、`linear_fc1`）反向传播时，有三个任务：
1. 计算 `dgrad`（上一层在等它，位于关键路径）
2. 对 `dgrad` 做 `Reduce-Scatter`（或 `All-Reduce`）通信
3. 计算 `wgrad`（只给本层优化器用，下一层不等它）

Megatron 的核心调度技巧是：**先算 `dgrad` $\rightarrow$ 立刻异步发射通信流 $\rightarrow$ 同时在计算流上执行 `wgrad` GEMM**，把通信延迟隐藏在 `wgrad` 的计算时间中。

```mermaid
flowchart LR
    UP["上游梯度进入 ColPar 反向"] --> DG["1. 计算 dgrad GEMM"]
    DG --> COMM["2. 异步 NCCL Reduce-Scatter / All-Reduce (通信流)"]
    DG --> WG["3. 同时计算 wgrad GEMM (计算流，掩盖通信)"]
    COMM --> PREV["传递梯度给上一层 RMSNorm"]
    WG --> OPT["累加至本地参数梯度 Buffer"]
```

### 2. 激活重计算（Activation Checkpointing / Recompute）

随着序列长度 $S$ 增大，第五节表格最右侧缓存的激活值会迅速吃满显存。Megatron 提供两档权衡策略：

* **Selective Recompute（选择性重计算）**：只丢弃那些 **“显存大但重算极快”** 的算子输出（如 Attention Softmax、RMSNorm、SwiGLU 激活），保留大 GEMM 的输入，用极小算力开销换取大幅显存下降。
* **Full Recompute（全量重计算）**：整层仅保存入口张量 $X \in \mathbb{R}^{(S/T) \times H}$，反向走到该层时**临时重跑一遍整层前向**再算反向（约增加 33% 计算量，换取最低显存峰值）。

### 3. 全局 3D/4D 并行在单层上的接入点

将单层放回完整的 Megatron 分布式训练集群中，其余并行维度的介入位置非常清晰：

* **PP（流水线并行）**：不改动单层内部任何计算，仅在 Stage 边界层的前向末尾发 `P2P Send(X_out)` 给下一个 Stage，反向末尾发 `P2P Send(∇X)` 给上一个 Stage。
* **DP（数据并行 / Distributed Optimizer）**：各层反向算出本地 `wgrad` 后，后台异步按梯度桶（Bucket）跨 DP 组做 **`Reduce-Scatter`** 汇总梯度，各 DP 卡更新自己负责的那一份优化器状态，在下一 Step 前向之前再异步 **`All-Gather`** 同步最新权重。
* **CP（上下文并行，针对超长文本）**：仅在第 3 步 **Attention 内部** 生效，将序列进一步切分到 CP 组，通过 Ring Attention 或 All-Gather KV 通信完成跨卡注意力计算，MLP 与 RMSNorm 完全感知不到 CP 的存在。

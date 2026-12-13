---
layout: ../../../layouts/PostLayout.astro
category: rl-infra
title: 从 SFT 到 GRPO / DAPO：面向 RL Infra 的无 Critic 算法速通教程
description: 用 SFT 与系统工程视角打通 GRPO / DAPO 的采样、组内优势与策略更新流程，并映射至 veRL / SGLang 等 RL Infra 模块。
date: 2026-12-4
---

> **阅读前提**：熟悉 LLM 的 SFT 训练（Next-Token Prediction、Cross-Entropy、Forward/Backward、显存构成），**零 RL 基础**。
> **本文目标**：不堆砌晦涩的 RL 数学证明，而是用 **SFT + 系统工程** 的语言，帮你彻底打通 GRPO / DAPO 的**采样、组内优势、策略更新**全流程，并直接把公式里的每一项映射到 `veRL` / `SGLang` / `AReaL` 等 RL Infra 的代码模块与性能瓶颈上。

---

## 1. 第一性原理：从 SFT 到 RL，只多了一个“带正负号的权重”

先回顾你最熟悉的 **SFT（监督微调）**。给定问题 $x$ 和标准答案 $y = (y_1, y_2, \dots, y_T)$，SFT 的 Loss 是对每个答案 token 做负对数似然（Cross-Entropy）：

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t})$$

它的直觉极其简单：**数据里给的每一个 token 都是“正确答案”，反向传播时把它们的生成概率统一往高了拉（权重恒为 $+1$）。**

那 **RL（强化学习 / 策略梯度 Policy Gradient）** 在干什么？只改变了两件事：
1. **数据不再是静态给定的，而是模型自己“考场作答”生成出来的**——即让当前模型采样生成回答 $y \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$（这一步叫 **Rollout / 采样**）。
2. **根据作答好坏，给每个 token 乘上一个带正负号的“优势权重” $A_t$**（Reward 高于平均则 $A_t > 0$，低于平均则 $A_t < 0$）：

$$\mathcal{L}_{\text{PG}}(\theta) = -\sum_{t=1}^{T} A_t \cdot \log \pi_\theta(y_t \mid x, y_{<t})$$

- 当 $A_t > 0$（答得好）：和 SFT 一模一样，把这些 token 的概率**往高拉**；
- 当 $A_t < 0$（答得差）：相当于“反向 SFT”，把这些 token 的概率**往低按**（“以后别这么写了”）。

> [!IMPORTANT]
> **为什么需要专门的 RL Infra？**
> SFT 是**纯离线训练**（数据已在磁盘上，GPU 只跑 Forward + Backward）。而 RL 要求在训练循环里**在线做自回归解码（Autoregressive Decoding）**、甚至调用外部沙箱执行代码并打分。推理（Memory-bound、KV Cache、长尾变长）与训练（Compute-bound、FSDP/Megatron 梯度显存）被强塞进同一个循环，这就是 RL Infra 诞生的根本原因。

---

## 2. 为什么抛弃 PPO 的 Critic，转向无 Critic 的 GRPO？

在早期的 **PPO（Proximal Policy Optimization）** 中，为了准确估计“某一步到底比平均水平好多少（即 $A_t$）”，必须额外训练一个和主模型同样大小的 **Critic（Value Model）** 来预测每个 token 位置的期望收益。

这在 **系统工程（MLSys）** 上是一场显存与通信灾难——单步训练必须在显存里同时伺候 **4 个大模型**：

| 模型角色 | PPO（有 Critic） | GRPO（无 Critic + 可验证奖励） | DAPO（无 Critic + 去 KL） |
| :--- | :--- | :--- | :--- |
| **Actor（策略模型 $\pi_\theta$）** | 需要（训练 + 优化器状态） | 需要（训练 + 优化器状态） | 需要（训练 + 优化器状态） |
| **Critic（价值模型 $V_\phi$）** | **需要（同尺寸训练 + 优化器！）** | **彻底取消** | **彻底取消** |
| **Reference（参考模型 $\pi_{\text{ref}}$）** | 需要（仅推理，算 KL 惩罚） | 需要（仅推理，算 KL 惩罚） | **常设 $\beta=0$，可取消！** |
| **Reward Model（奖励模型）** | 需要（大模型打分） | **规则/沙箱验证（无 GPU 显存）** | **规则/沙箱验证（无 GPU 显存）** |

**GRPO（Group Relative Policy Optimization）的天才简化**：
既然训练一个 Critic 模型既贵又不准，那不如**对同一个问题 $q$，让 Actor 一口气考 $G$ 次（比如 $G=8$ 或 $16$ 份卷子），直接拿这 $G$ 份卷子的平均分当基准线（Baseline）**——考得比组内平均分高就奖励，低就惩罚！

于是 Critic 被砍掉，直接省下了近 **50% 的训练显存与计算量**，这正是 DeepSeek-R1 之后无 Critic 算法一统天下的根本原因。

---

## 3. GRPO 端到端全流程拆解（四大阶段）

一个标准的 GRPO RL Step 包含 4 个阶段，下面按执行顺序拆解，并同步标出你在 Infra 中会看到的对应环节：

```mermaid
flowchart TD
    S1["1. 组采样 Rollout (SGLang / vLLM): 每个 Prompt 采样 G 条轨迹"] --> S2["2. 奖励与组内优势 (Sandbox + CPU): 打分并算 Z-score 优势值 A_i"]
    S2 --> S3["3. 策略更新 Train (FSDP / Megatron): 算 log_prob, Clip Loss, 反向传播更新权重"]
    S3 --> S4["4. 权重同步 Weight Sync (NCCL / IPC): 将新权重同步回推理引擎"]
    S4 -->|"下一轮 RL Step"| S1
```

---

### 阶段 1：组采样（Group Sampling / Rollout）
- **做法**：从任务池取一批 Prompt（假设 Batch Size 为 $B$），对每个 Prompt $q$，用当前旧策略 $\pi_{\theta_{\text{old}}}$（通常是带一定 Temperature 的随机采样，保证多样性）并行生成 **$G$ 条完整输出轨迹**：
  $$\{o_1, o_2, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$$
  因此这一步总共产生 $B \times G$ 条轨迹。
- **在 Agentic RL 中的形态**：每条轨迹 $o_i$ 不再是一次性生成完的纯文本，而是一个多轮循环：
  `模型生成思考+工具调用 → 暂停解码 → 沙箱执行代码/搜索 → 拼接 Observation → 模型继续解码 → ... → 结束`
- **Infra 视角**：
  - 同组 $G$ 条轨迹共享完全相同的长前缀 $q$（System Prompt + 工具定义 + 问题描述），这正是 SGLang 的 **RadixAttention / Prefix Cache** 发挥巨大威力的地方。
  - 这阶段还会得到采样时的旧概率分布信息 $\log \pi_{\theta_{\text{old}}}(o_{i,t})$（具体由谁算见第 5 节的“训推不一致”陷阱）。

---

### 阶段 2：奖励计算与组内优势（Reward & Group Advantage）

1. **轨迹级打分（Outcome Reward）**：把每条完整轨迹 $o_i$ 丢进验证器（例如 Coding Agent 跑 `pytest` 单测），得到一个标量奖励 $r_i$（比如全通过为 `1.0`，失败为 `0.0`）。
2. **组内归一化算优势（Group Advantage）**：对同一道题 $q$ 下的这 $G$ 个分数做组内标准化（Z-score）：

$$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1, r_2, \dots, r_G\})}{\text{std}(\{r_1, r_2, \dots, r_G\}) + \epsilon}$$

3. **广播到 Token 级**：在 GRPO 中，同一条轨迹 $o_i$ 里的每一个**模型生成的 token** $t$ 共享同一个优势值：$\hat{A}_{i,t} = \hat{A}_i$。

#### 手算例子（10 秒看懂）
假设一道编程题采样 $G = 4$ 条轨迹，单测结果 $r = [1, 1, 0, 0]$：
- $\text{mean} = 0.5$，$\text{std} = 0.5$；
- 算出组内优势：$\hat{A} = [+1.0,\ +1.0,\ -1.0,\ -1.0]$。
- **边界情况（极重要！）**：如果 4 条全对 $[1, 1, 1, 1]$ 或全错 $[0, 0, 0, 0]$，分子全为 0，则 $\hat{A} = [0, 0, 0, 0]$——**这条题白采样了，梯度完全为 0！**（这就是后面 DAPO 提出 Dynamic Sampling 的原因。）

#### Agentic RL 的核心细节：Multi-turn Loss Mask
在多轮 Agent 轨迹里，整条 token 序列是由**模型生成的 token** 和 **外部环境返回的 token** 交替拼成的：

| 序列片段 | Prompt（题目） | 第 1 轮思考 + 工具调用 | 沙箱返回 stdout/报错 | 第 2 轮修复代码 | 沙箱返回 Pass | 最终回复 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **谁生成的？** | 用户 | **模型** | 外部环境 | **模型** | 外部环境 | **模型** |
| **`loss_mask`** | `0` | **`1`** | `0` | **`1`** | `0` | **`1`** |

> [!CAUTION]
> **为什么环境 Observation 必须 `loss_mask = 0`？**
> 1. 沙箱报错输出是客观世界决定的，不是模型能控制的动作，强行拉高/压低它的生成概率会导致策略学歪；
> 2. 在工程实现上（比如 `veRL` 的 `AgentLoop`），**Tokenizer 拼接时的特殊字符（如 `<|im_end|>`、换行符）很容易导致 `loss_mask` 错位 1 个 token**，这是 Agentic RL 训练崩盘的头号低级 Bug。

---

### 阶段 3：策略更新（Clipped Surrogate Objective + KL 惩罚）

拿到 $(q, o_i, \hat{A}_i, \text{loss\_mask}, \log \pi_{\theta_{\text{old}}})$ 后，就进入训练引擎（FSDP / Megatron）做反向传播更新参数 $\theta$。

你可能会问：为什么不直接算 $-\hat{A}_i \log \pi_\theta$，而要引入一个复杂的 **Ratio（重要性采样比）** 和 **Clip（裁剪）**？

**核心原因：采样太贵了！** 我们辛辛苦苦采了一大批轨迹（Rollout），通常会把这批数据切成若干个 Mini-batch 做多步梯度更新（甚至在异步 RL 里，采数据时用的是更旧的权重）。一旦更新了第一步，当前正在训练的新模型 $\pi_\theta$ 就不再等于采样时的旧模型 $\pi_{\theta_{\text{old}}}$ 了。

为了防止一步迈得太大把模型训崩（策略坍塌），GRPO 沿用了 PPO 的 **重要性采样比率 $\rho_{i,t}(\theta)$** 与 **双边裁剪（Clip）**：

$$\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})} = \exp\Big(\log \pi_\theta(o_{i,t}) - \log \pi_{\theta_{\text{old}}}(o_{i,t})\Big)$$

标准 GRPO 的最大化目标函数为（训练时取负号作 Loss）：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G} \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \Bigg[ \min\Big(\rho_{i,t}(\theta)\hat{A}_i,\ \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon\big)\hat{A}_i\Big) - \beta \cdot \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \Bigg]$$

*(注：实际求和只在 `loss_mask == 1` 的 token 上进行，$|o_i|$ 为有效 token 数。)*

#### 用直觉理解公式里的两项：
1. **$\min(\rho \hat{A},\ \text{clip}(\rho, 1-\varepsilon, 1+\varepsilon)\hat{A})$ 在干嘛？（假设 $\varepsilon = 0.2$）**
   - 当 $\hat{A}_i > 0$（好动作，想拉高概率）：如果新概率已经比旧概率高出 20%（$\rho > 1.2$），裁剪生效，**梯度变为 0，不再继续猛拉**，防止过拟合这一条轨迹。
   - 当 $\hat{A}_i < 0$（坏动作，想压低概率）：如果新概率已经比旧概率跌了 20%（$\rho < 0.8$），裁剪生效，**梯度变为 0，不再继续猛踩**，防止把模型语言能力踩废。
   - *一句话总结：好动作拉一点就停，坏动作按一点就停，小步快跑才不训崩。*
2. **KL 惩罚项 $\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 在干嘛？**
   - 拉住当前模型 $\pi_\theta$，别离初始 SFT 参考模型 $\pi_{\text{ref}}$ 跑太远（防止模型为了骗奖励开始吐乱码，即 Reward Hacking）。
   - GRPO 工程上常用 Schulman 的无偏低方差近似（保证结果恒 $\ge 0$）：
     $$\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \approx \frac{\pi_{\text{ref}}(o_{i,t})}{\pi_\theta(o_{i,t})} - \log \frac{\pi_{\text{ref}}(o_{i,t})}{\pi_\theta(o_{i,t})} - 1$$

---

### 阶段 4：权重同步（Weight Sync / Refit）
训练引擎更新完 $\theta \to \theta_{\text{new}}$ 后，推理引擎（SGLang/vLLM）手里拿着的还是旧权重。因此必须把新参数从训练引擎的分布式切分格式（如 FSDP/Megatron 的 TP/PP/DP Shards）重排并同步到推理引擎显存中，然后开启下一轮 Step。

---

## 4. 从 GRPO 到 DAPO：工业界实战必须知道的 4 大魔改

原生 GRPO 在大规模长思考（Long-CoT）与 Agentic RL 训练中很快暴露出 4 个致命缺陷。字节 Seed（也就是 `veRL` 团队）提出的 **DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization）** 逐一修复了它们——**而且这 4 个改动全部直接改变了 RL Infra 的设计！**

| DAPO 核心改进 | 原生 GRPO 的痛点 | DAPO 的改法 | 对 RL Infra 的直接影响 |
| :--- | :--- | :--- | :--- |
| **1. Clip-Higher（非对称裁剪）** | 上下对称裁剪 $\varepsilon=0.2$ 导致原本概率极低的探索性 token（如 $0.01 \to 0.012$）几乎涨不动，引发**熵坍塌**（模型越来越死板、不探索） | 调高上界、保留下界，例如 $\varepsilon_{\text{low}}=0.2,\ \varepsilon_{\text{high}}=0.28$，给好但低概率的探索动作更大提权空间 | 只需改两个超参，但**监控曲线（Entropy、Clip Fraction）**成为排查 RL 健康的必看指标 |
| **2. Dynamic Sampling（动态采样）** | 训练中后期大量题目组内全对或全错，$\hat{A}_i=0$，有效 Batch Size 暴跌且白烧算力 | 持续采样并丢弃全对/全错的组，直到凑满固定数量**“既有对又有错（$0 < \text{acc} < 1$）”**的组才进训练 | **彻底打破固定 Batch 推理！** Rollout 引擎必须支持**超采（Oversampling）与流式动态过滤调度** |
| **3. Token-Level Loss（Token 级平均）** | 原生 GRPO 先对每条轨迹除以长度 $\lvert o_i \rvert$ 再平均。导致 50 token 的水回复和 4000 token 的深度推理权重一样大，且超长坏回答的惩罚被严重稀释，引发**输出长度失控（废话连篇）** | 取消单条轨迹长度归一，直接对整个 Batch 的所有有效 token 统一平均：$\frac{1}{\sum_{i=1}^G \lvert o_i \rvert}\sum_{i=1}^G \sum_{t=1}^{\lvert o_i \rvert}(\dots)$ | 极度契合 **Sequence Packing（去 Padding 拼接）**，但多卡 DP 同步梯度时需按全局有效 token 数做 All-Reduce 归一化 |
| **4. Overlong Shaping + 去 KL（$\beta=0$）** | 超长截断的样本直接给 $-1$ 惩罚噪声极大；且长思考/Agent 任务需要模型大幅偏离 SFT 分布，KL 惩罚反而束缚了上限 | 过滤被强行截断的样本或加软长度惩罚；并且通常直接**去掉 KL 惩罚（$\beta=0$）** | **重大系统红利：不再需要加载和前向计算 Reference Model $\pi_{\text{ref}}$**，省显存又省算力！ |

---

## 5. 桥梁章节：把公式直接翻译成 RL Infra 的张量与系统坑

这部分是你接下来读 `veRL` / `SGLang` / `AReaL` 源码时最值钱的“翻译字典”。

### 5.1 公式符号 ↔ Infra 引擎与张量映射表

| 公式符号 | 含义 | 通常由谁计算？ | 计算性质 | 张量 Shape | 核心系统开销 / 风险 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $o_i$ | 生成的 token ID 序列 | 推理引擎（SGLang / vLLM） | 自回归解码（Memory-bound） | `[B*G, L]` | **占总耗时 60%–80%**；受长尾轨迹和沙箱 I/O 支配 |
| `loss_mask` | 标识模型生成 token 的掩码 | Rollout Worker / Env Loop | CPU 拼接 | `[B*G, L]` | 多轮拼接时极易因 Chat Template 错位引发隐蔽 Bug |
| $\hat{A}_i$ | 组内优势标量 | Controller / Driver | 轻量 CPU 计算 | `[B*G]` $\to$ `[B*G, L]` | 计算本身几乎零开销，依赖全组轨迹完成（同步阻塞点） |
| $\log \pi_{\theta_{\text{old}}}$ | 采样时的旧对数概率 | 见下方 **5.2 重点剖析** | Forward-only（无梯度） | `[B*G, L]` | **训推精度不一致（Mismatch）的直接引爆点** |
| $\log \pi_{\text{ref}}$ | 参考模型对数概率（若 $\beta>0$） | Ref Worker（FSDP/Megatron） | Forward-only（无梯度） | `[B*G, L]` | 额外占用一份模型权重显存与一次全序列 Prefill 耗时 |
| $\log \pi_\theta$ | 当前待更新策略的对数概率 | Actor Worker（FSDP/Megatron） | **Forward + Backward** | `[B*G, L]` | 显存大户（Activation + 梯度 + 优化器），需配合 `varlen` Packing 降 Padding 浪费 |

---

### 5.2 读 `veRL` 源码时必遇的 3 个底层系统真相

#### 真相 1：`old_log_probs` 到底是谁算的？（引出 Train-Inference Mismatch）
新手读 `veRL` 源码时常会困惑：**“SGLang/vLLM 采样时不是已经算过 logits 了吗，为什么 `veRL` 在训练前还要让 FSDP/Megatron 再跑一遍 `compute_log_prob` 重新算 `old_log_probs`？”**

答案藏在比率 $\rho_{i,t} = \exp(\log \pi_\theta - \log \pi_{\theta_{\text{old}}})$ 里：
- **底层硬件/算子差异**：推理引擎（SGLang/vLLM，常用 FlashInfer、FP8 量化、特定 MoE 路由实现）和训练引擎（Megatron/FSDP，常用 FlashAttention、BF16）虽然权重相同，但算出来的同一个 token 的 $\log \pi$ 存在数值误差！
- 如果直接拿 SGLang 的概率当 $\log \pi_{\theta_{\text{old}}}$，拿 Megatron 的概率当 $\log \pi_\theta$，那么**在第一步参数还没更新前（$\theta = \theta_{\text{old}}$），$\rho_{i,t}$ 就已经不等于 1.0 了**，长序列累积后甚至会直接触发 Clip 或引发梯度爆炸。
- **同步 vs. 异步的取舍**：
  - 在同步框架（如经典 `veRL`）中，用训练引擎重算一次 `old_log_probs`，能保证第 1 个 mini-batch 时 $\rho_{i,t} \equiv 1.0$（代价是多一次 Prefill 前向）；
  - 但在**全异步或严格追求一致性的 Agentic RL** 中，即便训练引擎重算了 `old_log_probs`，实际生成 token 的分布依然是推理引擎的分布（存在隐式 Off-policy 偏差），因此近年业界开始大量引入 **Rollout Importance Sampling / TIS（Truncated Importance Sampling）**，把推理引擎真实返回的 `rollout_log_probs` 也一并传给训练侧做纠偏！

#### 真相 2：为什么变长轨迹必须做 Sequence Packing（`remove_padding`）？
在 SFT 里，你可以提前把数据按相近长度拼好。但在 Agentic RL 里，同批次轨迹长度方差极大——有的简单任务 400 token 结束，有的复杂 Debug 轨迹跑到 32,768 token。
- 如果直接按批内最大长度 Pad 成规则矩形 `[B*G, 32768]` 喂给训练引擎，**90% 的显存和算力都在算无意义的 `<PAD>`**。
- 因此 RL Infra（如 `veRL` 的 `use_remove_padding=True`）必须在训练前把所有有效 token 压扁拼成一维紧致张量（FlashAttention `varlen` 接口），配合 DAPO 的 **Token-level Loss** 做动态微批均衡（Dynamic Batching，保证每张 GPU 卡分到的**总 token 数大致相等**，而不是轨迹条数相等，消除训练侧的卡间木桶效应）。

#### 真相 3：从公式看为什么“异步 Agentic RL”在数学上是合法的？
回顾一下：GRPO/DAPO 本身就有**重要性采样 $\rho_{i,t} = \pi_\theta / \pi_{\theta_{\text{old}}}$ + 非对称裁剪**，这天然允许训练数据来自稍旧一点的策略 $\pi_{\theta_{\text{old}}}$（Off-policy）。
- 因此，像 `AReaL`、`slime` 这类异步框架才敢大胆把推理池和训练池彻底解耦：推理机不停采样、塞进 Buffer，训练机凑够就更新权重并异步推送。
- **唯一的系统红线**：必须监控权重版本号差（Staleness）以及采样分布与当前分布的偏离度（被 Clip 掉的 token 比例 `clip_frac`），一旦 Staleness 过大导致大量 token 的 $\rho_{i,t}$ 落到裁剪区间外，有效梯度就会枯竭——这就是 **Rollout Infra 调度器必须在“GPU 利用率”和“数据新鲜度”之间做动态平衡**的数学根源。

---

## 6. 把全流程浓缩成 60 行可阅读伪代码

下面这段 PyTorch 风格的伪代码把 **多轮 Agentic DAPO（无 Critic、Token-level Loss、Clip-Higher、无 KL）** 的一个完整 Step 串了起来——看懂它，你再去读 `veRL` 的 `RayPPOTrainer.fit()` 就会有种“原来代码就是把这几步分布式化了”的通透感：

```python
# 假设我们有:
# - rollout_engine: SGLang / vLLM 推理服务 (持有权重 theta_old)
# - actor_engine:   FSDP / Megatron 训练引擎 (持有可训练权重 theta)
# - sandbox_pool:   高并发异步代码/工具执行沙箱池

for rl_step in range(total_steps):
    # ==================== 1. 组采样 + 动态过滤 (Rollout + Sandbox) ====================
    valid_trajectories = []
    while len(valid_trajectories) < target_batch_size:
        prompt = task_pool.sample()
        # 并行启动 G 条多轮 Agent 轨迹 (共享 prompt 前缀 -> RadixCache 命中)
        group_trajs = async_run_agent_group(
            prompt=prompt,
            group_size=G,
            rollout_engine=rollout_engine,
            sandbox_pool=sandbox_pool,
        )
        # 每条 traj 包含: token_ids, loss_mask (仅模型生成位置为 1), reward (标量)
        rewards = torch.tensor([t.reward for t in group_trajs], dtype=torch.float32)

        # DAPO Dynamic Sampling: 过滤全对或全错 (std == 0 -> 无梯度信号) 的组
        if rewards.std() < 1e-6:
            continue

        # ==================== 2. 组内优势计算 (Group Advantage) ====================
        advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        for traj, adv in zip(group_trajs, advantages):
            traj.advantage = adv  # 标量，后续广播到该轨迹所有 loss_mask==1 的 token
            valid_trajectories.append(traj)

    # ==================== 3. 计算 old_log_probs (可选: 训推对齐) ====================
    # 在同步模式下，常由 actor_engine 做一次无梯度的 Forward 算出 old_log_probs
    # (或在异步模式下，结合 rollout_engine 返回的 log_probs 做重要性采样纠偏)
    batch = pack_sequences_without_padding(valid_trajectories)  # 压扁去 Padding
    with torch.no_grad():
        old_log_probs = actor_engine.forward_log_probs(batch.token_ids)

    # ==================== 4. 策略更新 (DAPO Clip-Higher + Token-Level Loss) ====================
    for mini_batch in split_into_balanced_minibatches(batch):
        # 计算当前可训练策略的 log_probs (带计算图)
        curr_log_probs = actor_engine.forward_log_probs(mini_batch.token_ids)

        # 重要性采样比率 rho = pi_theta / pi_old
        log_ratio = curr_log_probs - mini_batch.old_log_probs
        ratio = torch.exp(log_ratio)

        adv = mini_batch.advantages  # 已广播为 token 级 [total_tokens]
        mask = mini_batch.loss_mask  # 模型生成 token 为 1，Prompt & 沙箱输出为 0

        # DAPO Clip-Higher: 非对称上下界 (例如 eps_low=0.2, eps_high=0.28)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv
        per_token_loss = -torch.min(surr1, surr2)

        # DAPO Token-Level Loss: 所有有效 token 等权平均 (跨卡 DP 需按全局有效 token 数归一)
        loss = (per_token_loss * mask).sum() / mask.sum().clamp_min(1.0)

        actor_engine.backward_and_step(loss)

    # ==================== 5. 权重同步 (Weight Sync / Refit) ====================
    # 若为混部架构: actor 卸载优化器/显存 -> rollout 唤醒 -> NCCL/IPC 同步新权重
    sync_weights_to_rollout(src=actor_engine, dst=rollout_engine)
```

---

## 7. 下一步怎么直接切入 RL Infra 实战？

看完这份文档后，你已经具备了读懂主流 RL Infra 框架所需的全部算法直觉。建议按下面 3 步立刻把“概念”变成“体感”：

1. **对着第 6 节的伪代码去读 `veRL` 的主循环**（重点对照 `RayPPOTrainer` 与多轮 `AgentLoop`）：你会立刻识别出每一行伪代码在真实分布式代码里对应的 Ray Remote 调用与显存切换操作。
2. **盯紧 4 条训练监控曲线**：以后你自己跑实验时，除了 Reward，重点看 `entropy`（是否坍塌）、`clip_frac`（是否更新步子太大或训推偏离）、`response_length`（是否失控变长）以及 `rollout_time vs. train_time`（系统的真实时间瓶颈在哪）。
3. **跑通一次最小闭环并抓 Trace**：哪怕先用一个小模型（如 1.5B/3B/7B）在实验室卡上跑通一次多轮工具调用的 GRPO/DAPO 步进，亲眼看看 `old_log_probs`、`loss_mask` 和 Rollout 甘特图里的气泡，你就真正跨进 Agentic RL Infra 的大门了。

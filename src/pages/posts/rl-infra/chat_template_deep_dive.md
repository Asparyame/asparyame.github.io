---
layout: ../../../layouts/PostLayout.astro
category: rl-infra
title: 对 Chat Template 的一次深入探究
description: 从一个关于 TITO 的朴素直觉出发，顺着 veRL 的 ContinuousTokenBuilder 与 vLLM 的 DeepSeek-V4 编码实现，梳理 Chat Template 在多轮 Agentic RL 中扮演的真实角色。
date: 2026-12-20
---

最近在看多轮 Agentic RL 里的 TITO（Token-In-Token-Out）与 Loss Masking 时，我心里一直卡着一个很具体的问题：

> 既然 TITO 的核心原则是“绝不把模型 decode 出来的文本重新 encode”，那社区为什么还要花这么大篇幅讨论 Jinja2 Chat Template、Prefix-Preserving 和 Delta-Diff 分词？这些不都只是前端把消息拼成字符串的渲染细节吗？

在单轮 RL 里，这个直觉其实是对的：初始 prompt 编码一次，推理引擎吐出 `output_ids`，原样交给 trainer 算梯度，后续几乎不再碰模板。所以我一开始下意识把 Chat Template 当成了类似 Web 前端模板的东西——只负责把对话格式化得好看一点，只要不重编码模型自己的输出，它就不该影响训练。

但顺着多轮工具调用的数据流推演了一遍，又翻开本地 `veRL` 的 `verl/utils/tokenizer/` 源码核对之后，我很快推翻了自己最初的想法。不仅明白为什么哪怕死守 TITO 也绕不开 Chat Template，还在同一个目录里意外看到了一个很有意思的工程事实：**当模型协议复杂到一定程度时，Jinja2 本身也开始兜不住了。**

这篇笔记按我当时排查的顺序，把从产生疑惑、读懂架构，到看明白 vLLM 与 veRL 为何各自给 DeepSeek-V4 重写编码器的整个过程记录下来。

---

## 一、把第 1 轮到第 2 轮走通，直觉在哪里失效了？

为了验证“不重编码就万事大吉”这个想法，我顺着最简单的多轮链路走了一遍：

1. 第 1 轮结束，推理引擎返回 `output_ids`（模型吐完工具调用和 `<|im_end|>` 停机）。我严格遵守 TITO，原样保留 `tokens = prompt_ids + output_ids`，绝不重编码。
2. 工具解析器把 `output_ids` decode 成文本（仅用于解析参数，不回写序列），送进沙箱执行，拿回一段纯 Python 字符串：`tool_out = "2 passed"`。

走到这里，问题立刻就卡住了：**手里现在只有一段新产生的纯文本 `"2 passed"`，怎么把它变成 token IDs 接在 `tokens` 后面，开始第 2 轮推理？**

就这一步，连续撞上三堵绕不开的墙。

### 1. Chat Template 不是展示层，而是刻在权重里的输入协议

我显然不能直接 `tokenizer.encode("2 passed")` 硬拼在 `output_ids` 后面。模型在底层根本不认识 JSON 里的 `"role": "tool"`，它在 SFT 与后训练阶段被驯化成只认一组精确的特殊 token 包装格式。例如 Qwen 风格期待看到的其实是：

```text
\n<|im_start|>user\n<tool_response>\n2 passed\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n
```

而不同模型的写法完全不同：
- **Qwen2.5 / Qwen3**：`<|im_start|>user\n...<|im_end|>\n`，其中 `tool` 消息被包进 `user` 块内的 `<tool_response>` 标签中；
- **Llama 3**：`<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n...<|eot_id|>`，头部后面是两个换行，工具角色叫 `ipython`；
- **DeepSeek 系列**：`<｜begin▁of▁sentence｜><｜User｜>...<｜Assistant｜><think>...`，连里面的竖线 `｜` 和下划线 `▁` 都是特殊 Unicode 字符，不是普通 ASCII。

哪怕只漏掉一个换行符，对人眼来说毫无区别，对模型来说却是训练阶段从未见过的 token 组合（OOD），轻则工具调用格式崩坏，重则思考模式直接失效。

这就解释了为什么 Hugging Face 生态里普遍用 **Jinja2** 来承载 Chat Template。Jinja2 本来是 Python 生态里的文本模板引擎，语法核心就是变量插值 `{{ ... }}` 和控制流 `{% for / if %}`。选中它有两个很实际的理由：一是它跑在沙箱里，可以直接作为纯文本放进 `tokenizer_config.json` 随权重分发，不需要加载模型时执行任意 Python 代码；二是它足以表达条件逻辑（比如是否传入 `tools` schema、是否开启 `enable_thinking`、连续多条 `tool` 消息如何打包）。

因为这套格式是模型厂商做后训练时亲手喂进权重的，词表里的 special token ID 也与它强绑定，所以**只有模型权重包自带的那份模板逻辑，才能作为训练、推理、部署三端对齐的唯一真源（Source of Truth）**。只要多轮交互中有新产生的环境或工具文本需要编进上下文，就必须走这份真源，躲不开。

### 2. 不能单独把新消息丢给 `apply_chat_template`

既然必须调模板，下一个自然的想法是：我只把新来的 `tool_msg` 传给 `apply_chat_template([tool_msg], add_generation_prompt=True)`，不碰历史消息总可以吧？

实际一试同样会出错：
- 许多模板看到输入列表只有 1 条消息（`loop.first`）时，会认为这是整场对话的开头，自动在最前面注入 `[BOS]` 以及一整段默认 system prompt（例如 `"You are a helpful assistant."`）。直接拼到第 1 轮后面，对话中间就会凭空多出一个 BOS 和 system prompt。
- 不少模板对角色顺序有严格校验，单独传一条 `role="tool"` 会因为前面没有对应的 `assistant(tool_calls)` 直接报错或渲染出错误格式。

### 3. 接缝处存在“停机位置 ≠ 模板边界”的错位

即便把新消息本身编对了，把它和上一轮 `output_ids` 接在一起时，接缝处还有两个非常隐蔽的边界问题：

- **尾部丢分隔符**：推理引擎生成到 `<|im_end|>`（stop token）就会立刻停机，它永远不会自己吐出模板里紧跟在 `<|im_end|>` 后面的那个换行符 `\n`。如果直接把下一轮的 `<|im_start|>user...` 接上去，每一轮交界处都会静默丢掉一个换行 token。
- **头部预填不该算 Loss**：在思考模式下，`add_generation_prompt=True` 追加的往往不只是 `<|im_start|>assistant\n`，还会顺手预填 `<think>\n`。这个 `<think>\n` 是模板塞进 prompt 的脚手架，不是模型采样出来的，它的 `loss_mask` 必须是 `0`；模型真正生成的第 1 个 token 在 `<think>\n` 之后。

到这里我才意识到，**“不重编码”只保证了 assistant 已经吐出的那一段不漂移；而新进来的环境文本怎么按协议编码、怎么和上一轮严丝合缝地接上、哪些接缝 token 该标 `0` 哪些标 `1`，才是多轮 TITO 真正的工程难点。**

---

## 二、翻开 `veRL` 源码：通用架构是怎么靠 Jinja2 兜底的？

带着上面三个问题，我打开了本地 `veRL` 里的多轮 rollout 代码（`veRL` 将这套 TITO 机制称为 **Continuous Token**），把 `chat_template.py`、`continuous_token.py` 和 `tool_agent_loop.py` 串起来看了一遍，很多零散的概念一下子全对上了。

### 1. 用假前缀做 Delta-Diff，抠出干净的增量 token

为了解决“单传 `[new_msg]` 会混入 BOS 和默认 system prompt”的问题，`veRL` 在 `verl/utils/tokenizer/continuous_token.py`（`L243–291`）里用了一个非常干脆的办法——**Delta-Diff（前缀差分）**：

```python
def render_delta_token_id(
    self,
    prefix_messages: list[dict[str, Any]],
    appended_messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    tools: list[dict[str, Any]] | None = None,
) -> list[int]:
    prefix_token_ids = self._render_tokens(prefix_messages, add_generation_prompt=False, tools=tools)
    full_token_ids = self._render_tokens(
        prefix_messages + appended_messages,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
    )
    if full_token_ids[: len(prefix_token_ids)] != prefix_token_ids:
        roles = [message.get("role") for message in appended_messages] or ["generation_prompt"]
        raise ValueError(f"Continuous Token token-id suffix diff failed for roles: {roles}")
    return full_token_ids[len(prefix_token_ids) :]
```

在编码工具返回（`_tokenize_tool_group`）时，它直接构造了一组最小化的合法假前缀：

```python
[_SYNTHETIC_SYSTEM_MESSAGE, _SYNTHETIC_USER_MESSAGE, synthetic_assistant]
```

拿假前缀垫在前面分别渲染一次，再相减切片。这样一来：
- BOS、默认 system prompt 以及角色前驱约束全部落在 `prefix_token_ids` 里，切片时被干净抵消；
- 中间那句 `full_token_ids[: len(prefix_token_ids)] != prefix_token_ids` 顺手充当了**前缀保序哨兵**——一旦模板渲染或 BPE 分词在边界处修改了前文哪怕 1 个 token，立刻 fail-fast 抛异常，不让误差静默溜进训练。

### 2. 用 `MergeResult` 显式管理接缝 token

至于上面提到的“模型停在 `<|im_end|>` 丢了尾随 `\n`”，`verl/utils/tokenizer/chat_template.py`（`L42–60`）的 `initialize_turn_separator` 里写得非常直白：用一空一非空两条 user 消息做差分，抠出闭合 token 之后隐藏的 turn separator（例如 Qwen 的 `\n`，token id `198`）。

而在 `verl/utils/tokenizer/continuous_token.py`（`L37–55`）里，每次拼接都会返回一个 `MergeResult`：

```python
@dataclass(frozen=True)
class MergeResult:
    token_ids: list[int]
    appended_token_count: int
    kind: MergeKind = "context"
    inserted_token_ids: list[int] = field(default_factory=list)
    removed_prefix_token_count: int = 0
```

这里面最值得细看的是后两个字段：
- **`inserted_token_ids`**：框架在接缝处补出来的边界 token（比如补回的 `\n` 或 EOS）。文档注释里明确约束：*Boundary tokens are not model-generated and therefore must not carry loss or model logprobs.*
- **`removed_prefix_token_count`**：拼接时如果必须删掉前文末尾的过期边界 token，精确记录删了几个。

往上翻一层到 `verl/experimental/agent_loop/tool_agent_loop.py`（`L279–303`、`L400–419`），就能看到 `ToolAgentLoop` 如何消费这个 `MergeResult`：每一轮无论是合并 assistant 输出还是合并工具响应，都会把 **`prompt_ids`、`response_mask`、`response_logprobs`、以及 MoE 模型的 `routed_experts`** 四张表同步裁剪和拼接——哪怕边界处删掉 1 个 token，`routed_experts` 也跟着同步裁掉对应行，保证训练侧拿到的所有张量逐位对齐。

---

## 三、读到 `deepseek.py` 时的意外：当协议不再适合用 Jinja2 表达

看完 `continuous_token.py`，我本来以为这套架构到这里就已经闭环了：只要围绕模型自带的 Jinja2 模板做好 Delta-Diff 和边界修补，再加上 `continuous_token_check.py` 在训练启动前做一次一致性校验，就能通吃绝大多数模型。

但顺手点开同目录下的 `verl/utils/tokenizer/deepseek.py` 后，文件头部的注释（`L14–30`）让我停下来多看了几遍：

> DeepSeek-V4 does not use a role/content markup like ChatML. Turns are delimited by dedicated special tokens, a run of consecutive tool/user messages folds into a single user turn, and tool calls are written in DSML markup. `encode_messages` is a port of the encoder shipped with the model, which vLLM reimplements in `vllm/tokenizers/deepseek_v4_encoding.py`.
>
> The checkpoint ships no usable jinja template, so `DeepSeekV4ContinuousTokenBuilder` renders through `encode_messages` rather than `apply_chat_template`.

这段话背后的工程故事非常有意思。

### 1. 为什么 DeepSeek-V4 放弃了 Jinja2 模板？

往 `deepseek.py` 往下看就能感受到这套协议的复杂程度：
- 不再使用 ChatML 式的 `<|im_start|>role` 结构，而是用一组专用全角控制 token 划分轮次（`<｜begin▁of▁sentence｜>`、`<｜User｜>`、`<｜Assistant｜>`、`<｜latest_reminder｜>` 等）；
- 连续出现的 `user` 和 `tool` 消息需要自动折叠进同一个 user turn；
- 工具调用不再是简单的 JSON 字符串，而是专用的 DSML 标记格式（见 `verl/experimental/agent_loop/tool_parser.py` `L651–668`）：
  ```xml
  <｜DSML｜tool_calls>
  <｜DSML｜invoke name="func_name">
  <｜DSML｜parameter name="key" string="true">str_val</｜DSML｜parameter>
  <｜DSML｜parameter name="count" string="false">5</｜DSML｜parameter>
  </｜DSML｜invoke>
  </｜DSML｜tool_calls>
  ```
- 此外还交织了 `reasoning_effort`（`low / high / max` 对应不同系统提示词）、`task` 快捷指令 token，以及 `drop_thinking`（历史思考剥离）等状态逻辑。

当协议包含这么多有状态的折叠与格式化规则时，强行塞进一个几百行的 Jinja2 文本模板不仅极难维护，也极易在不同 Jinja 解析器实现里出细微偏差。于是模型官方干脆不再提供可用的 Jinja 模板，而是直接随 checkpoint 附带了一份参考编码器。

### 2. 全生态的连锁反应：vLLM 与 veRL 各自的 1:1 复刻

一旦“唯一真源”不再是通用的 Jinja2 字符串，下游所有推理引擎和 RL 训练框架就都失去了统一接口，只能各自把官方编码器按字节 1:1 移植一遍：

```text
[通用模型：Qwen / Llama / GLM ...]
  Model Checkpoint (chat_template.jinja)
        ├──▶ vLLM：直接走通用 Jinja2 apply_chat_template
        └──▶ veRL：走 ContinuousTokenBuilder (Jinja2 Delta-Diff)

[DeepSeek-V4：无可用 Jinja 模板]
  Model Checkpoint (官方参考编码器)
        ├──▶ vLLM：专门实现 deepseek_v4_encoding.py + deepseek_v4.py + parser/deepseek_v4.py
        └──▶ veRL：专门实现 deepseek.py (encode_messages + DeepSeekV4ContinuousTokenBuilder)
                   + tool_parser.py (DeepSeekV4ToolParser)
```

对照两个仓库的代码位置，可以清楚看到这种镜像关系：

- **vLLM 侧（GitHub 源码）**：
  - 核心编码器复刻：[vllm/tokenizers/deepseek_v4_encoding.py](https://github.com/vllm-project/vllm/blob/main/vllm/tokenizers/deepseek_v4_encoding.py)（也就是 `veRL` 注释里直接点名提到的文件）
  - Tokenizer 适配封装（`--tokenizer-mode deepseek_v4`）：[vllm/tokenizers/deepseek_v4.py](https://github.com/vllm-project/vllm/blob/main/vllm/tokenizers/deepseek_v4.py)
  - 输出解析器（`--tool-call-parser deepseek_v4` / `--reasoning-parser deepseek_v4`）：[vllm/parser/deepseek_v4.py](https://github.com/vllm-project/vllm/blob/main/vllm/parser/deepseek_v4.py)
- **veRL 侧（本地源码）**：
  - 路由分流：在 `verl/utils/tokenizer/continuous_token_wiring.py`（`L39–135`）里可以看到，`"deepseek_v2"` 和 `"deepseek_v3"` 走的是 `DEEPSEEK` 家族，但 `"deepseek_v4"` 被单独切出 `DEEPSEEKV4`，路由到 `DeepSeekV4ContinuousTokenBuilder`；
  - 绕开模板与差分：在 `verl/utils/tokenizer/deepseek.py`（`L319–394`）里，`DeepSeekV4ContinuousTokenBuilder` 不再调用 `apply_chat_template` 做两次渲染相减，而是直接调用移植来的 `encode_messages(..., add_bos_token=False, previous_role=...)` 生成增量文本并编码；
  - 配套解析器：`verl/experimental/agent_loop/tool_parser.py`（`L651–690`）注册了对应的 `DeepSeekV4ToolParser` 来解回 DSML 工具调用。

### 3. 一个把 Prefix-Preserving 讲透的细节

读 `DeepSeekV4ContinuousTokenBuilder` 时，我还注意到一个把前面所有理论串起来的细节。看 `verl/utils/tokenizer/deepseek.py`（`L395–417`）的 `_assert_prefix_is_stable`：

```python
def _assert_prefix_is_stable(
    self,
    previous_messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
) -> None:
    if not (self._enable_thinking and self._drop_thinking):
        return
    if tools or any(message.get("tools") for message in previous_messages):
        return
    if any(message.get("role") == "assistant" for message in previous_messages):
        raise ValueError(
            "DeepSeek-V4 Continuous Token cannot append after an assistant turn when thinking is "
            "enabled and drop_thinking is on, because dropping reasoning would rewrite the "
            "committed prefix. Pass tools, or set drop_thinking=False in chat_template_kwargs."
        )
```

这段判断非常克制，却把多轮 TITO 最本质的约束写死了：
- 如果开启了思考模式且 `drop_thinking=True`（又没有传入 `tools` 禁用该行为），那么每当新来一轮 `user` 消息，按官方编码器的完整定义，**前面已经提交的 assistant 轮里的 `<think>` 内容会被追溯删掉**；
- 这意味着已提交的前缀会被改写，不再满足 Prefix-Preserving——既没法复用 RadixCache，也没法把多轮安全地合并成一条 TITO 训练序列；
- 因此 `veRL` 选择在这里直接抛 `ValueError` 拒绝追加，而不是硬着头皮把不匹配的前缀拼下去。

紧接着的 `_merge_context_token_ids`（`L419–439`）也照应了前面提到的“接缝修补”：DeepSeek-V4 的 assistant 轮以 `<｜end▁of▁sentence｜>` 结尾，如果生成提前停机没吐出它，就由框架在接缝处显式补进 `prefix`，并登记到 `inserted_token_ids` 里确保不参与 loss 计算。

---

## 四、回头复盘：这次追查留下的几点认识

把这次从疑惑到读代码的过程收束一下，我最初的几个判断和实际看到的工程约束大致对应如下：

| 最初的看法 | 实际看到的工程约束 | 对应代码位置 |
| :--- | :--- | :--- |
| Chat Template 只是前端拼文本 | 它是刻在权重里的输入协议，必须以模型随包提供的编码逻辑为唯一真源 | `tokenizer_config.json` / `verl/utils/tokenizer/deepseek.py` (`L14–30`) |
| 只要不重编码模型输出就够了 | 多轮新增的环境/工具文本仍需按协议编码，且要隔离 BOS/默认 system 并修补接缝分隔符 | `verl/utils/tokenizer/continuous_token.py` (`L37–55`, `L243–291`) / `chat_template.py` (`L42–60`) |
| 多轮直接往后拼接就行 | 若协议存在 `drop_thinking` 等历史改写，会破坏 Prefix-Preserving，无法合为单条 TITO 序列 | `verl/utils/tokenizer/deepseek.py` (`L395–417`) |
| Jinja2 足以覆盖所有模型 | 当协议引入折叠轮次、DSML、思考剥离等有状态规则后，推理与 RL 框架被迫退回到 1:1 复刻官方编码器 | `verl/utils/tokenizer/deepseek.py` vs vLLM `deepseek_v4_encoding.py` |

回头看，这次追查其实帮我修正了一个很隐蔽的认知偏差：在单轮对话里不起眼的模板层，放到多轮 Agentic RL 里会直接变成连接**模型权重、推理引擎、训练框架**三方的协议边界。

Jinja2 之所以在很长一段时间里好用，是因为它用足够轻、足够安全的方式充当了各方之间的接口约定；而 DeepSeek-V4 让 vLLM 和 veRL 各自手写一遍编码器这件事，也恰好说明——随着推理模式、工具标记和多轮状态管理越来越复杂，**“如何把这份唯一真源干净地跨框架复用，同时满足 TITO 的前缀不变性”**，本身正在成为 AI Infra 里一个绕不开的新问题。

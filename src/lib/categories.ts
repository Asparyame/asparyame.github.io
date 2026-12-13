export const categories = [
  {
    slug: "rl-infra",
    title: "RL Infra",
    seriesTitle: "RL Infra 实战笔记",
    seriesBadge: "连载中",
    featuredSeries: true,
    colorVar: "var(--cat-rl-infra)",
    seriesSummary: "GRPO/DAPO 系统约束、veRL+Ray 数据面排障与 Megatron 并行通信。",
    description: "强化学习后训练基础设施：算法系统约束、Ray/veRL 控制面、Megatron 并行通信与实验分析。",
  },
  {
    slug: "inference",
    title: "推理系统",
    seriesTitle: "Mini-SGLang 源码拆解",
    seriesBadge: "核心系列",
    featuredSeries: true,
    colorVar: "var(--cat-inference)",
    seriesSummary: "逐行拆解 Mini-SGLang：前向算子、请求调度与 Radix KV Cache。",
    description: "深入 Mini-SGLang 等大模型推理框架的前向算子、请求调度与 KV Cache 实现。",
  },
  {
    slug: "agents",
    title: "Agent 设计",
    seriesTitle: "Agent 架构与反思",
    seriesBadge: "专题",
    featuredSeries: true,
    colorVar: "var(--cat-agents)",
    seriesSummary: "从演进路线到 Skills、仓库多 Agent 架构与超长上下文策略。",
    description: "从演进路线到 Skills、仓库多 Agent 架构与超长上下文策略。",
  },
  {
    slug: "engineering",
    title: "工程与基础设施",
    seriesTitle: "App Infra 工程系列",
    seriesBadge: "系列",
    featuredSeries: true,
    colorVar: "var(--cat-engineering)",
    seriesSummary: "中台、客户端与编译构建生产线，以及 SDK 产品工程实践。",
    description: "App Infra 中台、客户端与编译构建系列，以及 SDK 与产品工程实践。",
  },
  {
    slug: "papers-algorithms",
    title: "论文与算法",
    seriesTitle: "论文与公式推导",
    seriesBadge: "专题",
    featuredSeries: false,
    colorVar: "var(--cat-papers-algorithms)",
    seriesSummary: "记忆管理论文解析，以及注意力机制与强化学习基础公式推导。",
    description: "阅读记忆管理论文，推导注意力机制与强化学习基础算法。",
  },
  {
    slug: "notes",
    title: "随笔",
    seriesTitle: "随笔记录",
    seriesBadge: "日常",
    featuredSeries: false,
    colorVar: "var(--cat-notes)",
    seriesSummary: "博客的开始，以及技术学习之外的日常记录。",
    description: "博客的开始，以及学习之外的记录。",
  },
] as const;

export const featuredSeriesCategories = categories.filter((c) => c.featuredSeries);

export const categoryColorVar = (slug: string): string =>
  categories.find((c) => c.slug === slug)?.colorVar ?? "var(--accent)";

export const categoryUrl = (slug: string) =>
  `${import.meta.env.BASE_URL.replace(/\/$/, "")}/blog/${slug}/`;

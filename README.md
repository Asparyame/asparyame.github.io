# 阿斯巴盐的博客

> 理想伴星光，美梦与明天。记录 LLM 推理系统、RL 后训练基础设施、Agent 架构与算法推导中的思考与工程实践。

- **在线阅读**：<https://asparyame.github.io/>
- **RSS 订阅**：<https://asparyame.github.io/rss.xml>

---

## 内容专栏

文章按专题存放在 `src/pages/posts/<category>/` 目录下，与 `src/lib/categories.ts` 保持一一对应：

| 目录 (`category`) | 专栏 | 内容方向 |
| :--- | :--- | :--- |
| `rl-infra` | RL Infra | 强化学习后训练基础设施：算法系统约束、Ray / veRL 控制面、Megatron 并行通信与实验分析 |
| `inference` | 推理系统 | Mini-SGLang 等大模型推理引擎源码拆解与系统实现 |
| `agents` | Agent 设计 | Agent 演进路线、Skills、仓库架构与上下文策略 |
| `papers-algorithms` | 论文与算法 | 算法公式推导与论文阅读笔记 |
| `engineering` | 工程与基础设施 | App Infra、SDK 设计与工程实践 |
| `notes` | 随笔 | 学习之外的记录 |

---

## 写作约定

新增文章时，在对应分类目录下新建 `.md` 文件并使用如下 Frontmatter：

```yaml
---
layout: ../../../layouts/PostLayout.astro
category: rl-infra
title: 文章标题
description: 一句话摘要
date: 2026-12-13
tags: [RL Infra, Ray] # 可选
---
```

- `category` 需与所在目录名一致；新增分类时在 `src/lib/categories.ts` 中注册并创建同名目录。
- 文章访问路径为 `/posts/<category>/<slug>/`，`src/pages/posts/[slug].astro` 会自动为旧路径 `/posts/<slug>/` 生成跳转页，因此不同分类下的文件名建议保持唯一。
- 正文支持 **KaTeX 数学公式**、**Mermaid 图表**、**GitHub Callouts**（`[!NOTE]` / `[!TIP]` / `[!WARNING]` 等）以及代码块一键复制。

---

## 本地开发与部署

基于 **Astro** + **Tailwind CSS** 构建，支持本地全文搜索、目录滚动高亮、明暗主题切换与自动 RSS 生成。

```bash
npm install
npm run dev      # 本地预览：http://localhost:4321
npm run build    # 静态构建至 dist/
npm run preview  # 预览构建产物
```

推送到 `main` 分支后，由 `.github/workflows/deploy.yml` 通过 GitHub Actions 自动构建并部署至 GitHub Pages。

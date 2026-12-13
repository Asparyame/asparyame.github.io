import { defineConfig } from "astro/config";
import tailwindcss from "@tailwindcss/vite";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { remarkMermaid, remarkGithubCallouts, rehypeWrapTables } from "./src/lib/markdownPlugins.mjs";

export default defineConfig({
  site: "https://asparyame.github.io",
  trailingSlash: "always",
  vite: {
    plugins: [tailwindcss()],
  },
  markdown: {
    remarkPlugins: [remarkMath, remarkMermaid, remarkGithubCallouts],
    rehypePlugins: [rehypeKatex, rehypeWrapTables],
  },
});

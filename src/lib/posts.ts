import type { MarkdownInstance } from "astro";
import { categories } from "./categories";

export interface PostFrontmatter {
  title: string;
  description?: string;
  category: string;
  date?: string | Date;
  tags?: string[];
}

export interface PostEntry {
  url: string;
  slug: string;
  file: string;
  title: string;
  description: string;
  category: string;
  categoryTitle: string;
  date: Date;
  dateText: string;
  year: number;
  tags: string[];
  wordCount: number;
  readingMinutes: number;
  headings: string[];
  searchBody: string;
  raw: MarkdownInstance<PostFrontmatter>;
}

const rawModules = import.meta.glob<MarkdownInstance<PostFrontmatter>>(
  "../pages/posts/*/*.md",
  { eager: true },
);

const rawSources = import.meta.glob<string>("../pages/posts/*/*.md", {
  eager: true,
  query: "?raw",
  import: "default",
});

function parsePostDate(raw?: string | Date): Date {
  if (raw instanceof Date && !Number.isNaN(raw.getTime())) {
    return raw;
  }
  if (typeof raw === "string") {
    const match = raw.trim().match(/^(\d{4})-(\d{1,2})-(\d{1,2})/);
    if (match) {
      const year = Number(match[1]);
      const month = Number(match[2]);
      const day = Number(match[3]);
      return new Date(Date.UTC(year, month - 1, day));
    }
    const parsed = new Date(raw);
    if (!Number.isNaN(parsed.getTime())) {
      return parsed;
    }
  }
  return new Date(Date.UTC(2026, 0, 1));
}

function formatDate(date: Date): string {
  const y = date.getUTCFullYear();
  const m = String(date.getUTCMonth() + 1).padStart(2, "0");
  const d = String(date.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

function stripMarkdown(source: string): string {
  const withoutFrontmatter = source.replace(/^---[\s\S]*?---\s*/, "");
  return withoutFrontmatter
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/\$\$[\s\S]*?\$\$/g, " ")
    .replace(/\$[^$\n]+\$/g, " ")
    .replace(/!\[[^\]]*\]\([^)]*\)/g, " ")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/[#>*`_~|-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function countWords(plainText: string): number {
  const cjkChars = (plainText.match(/[\u4e00-\u9fff\u3400-\u4dbf]/g) || []).length;
  const latinWords = (
    plainText.replace(/[\u4e00-\u9fff\u3400-\u4dbf]/g, " ").match(/[A-Za-z0-9_]+/g) || []
  ).length;
  return cjkChars + latinWords;
}

function normalizePath(filePath: string): string {
  return filePath.replace(/\\/g, "/");
}

const categoryMap = new Map<string, string>(
  categories.map((item) => [item.slug, item.title]),
);

const entries: PostEntry[] = Object.entries(rawModules).map(([key, post]) => {
  const normalizedFile = normalizePath(post.file);
  const folder = normalizedFile.split("/").at(-2) ?? "";
  if (!categoryMap.has(folder) || post.frontmatter.category !== folder) {
    throw new Error(`Invalid post category: ${post.file}`);
  }

  const rawText = rawSources[key] ?? "";
  const plainText = stripMarkdown(rawText);
  const wordCount = countWords(plainText);
  const readingMinutes = Math.max(1, Math.ceil(wordCount / 380));
  const date = parsePostDate(post.frontmatter.date);
  const slug = normalizedFile.split("/").pop()!.replace(/\.md$/, "");
  const headings = post
    .getHeadings()
    .map((h) => h.text.trim())
    .filter(Boolean);

  return {
    url: post.url ?? "/",
    slug,
    file: normalizedFile,
    title: post.frontmatter.title,
    description: post.frontmatter.description?.trim() ?? "",
    category: folder,
    categoryTitle: categoryMap.get(folder) ?? folder,
    date,
    dateText: formatDate(date),
    year: date.getUTCFullYear(),
    tags: Array.isArray(post.frontmatter.tags) ? post.frontmatter.tags : [],
    wordCount,
    readingMinutes,
    headings,
    searchBody: plainText.slice(0, 2000),
    raw: post,
  };
});

export const sortedPosts: PostEntry[] = [...entries].sort((a, b) => {
  const diff = b.date.getTime() - a.date.getTime();
  if (diff !== 0) return diff;
  return a.slug.localeCompare(b.slug);
});

// Keep `posts` alias for compatibility
export const posts = sortedPosts;

export const postsInCategory = (slug: string): PostEntry[] =>
  sortedPosts.filter((post) => post.category === slug);

export const ACTIVE_SERIES_WINDOW_DAYS = 7;

export function latestPostInCategory(slug: string): PostEntry | undefined {
  return postsInCategory(slug)[0];
}

export function isCategoryRecentlyUpdated(
  slug: string,
  days = ACTIVE_SERIES_WINDOW_DAYS,
  now = new Date(),
): boolean {
  const latest = latestPostInCategory(slug);
  if (!latest) return false;
  const todayUtcMs = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
  const diffDays = (todayUtcMs - latest.date.getTime()) / 86_400_000;
  return diffDays >= -1 && diffDays <= days;
}

const totalWords = sortedPosts.reduce((sum, post) => sum + post.wordCount, 0);
const totalReadingMinutes = sortedPosts.reduce((sum, post) => sum + post.readingMinutes, 0);

export const siteStats = {
  postCount: sortedPosts.length,
  categoryCount: categories.length,
  totalWords,
  totalWordsWan: (totalWords / 10000).toFixed(1),
  totalReadingMinutes,
};

export function findPostByUrl(url: string): PostEntry | undefined {
  const normalized = url.endsWith("/") ? url : `${url}/`;
  return sortedPosts.find((post) => {
    const postUrl = post.url.endsWith("/") ? post.url : `${post.url}/`;
    return postUrl === normalized || decodeURIComponent(postUrl) === decodeURIComponent(normalized);
  });
}

export function getAdjacentPosts(url: string): { prev?: PostEntry; next?: PostEntry } {
  const current = findPostByUrl(url);
  if (!current) return {};
  const sameCategory = postsInCategory(current.category);
  const list = sameCategory.length > 1 ? sameCategory : sortedPosts;
  // Chronological ascending within category so "下一篇" advances to newer/next part
  const chronological = [...list].sort((a, b) => {
    const diff = a.date.getTime() - b.date.getTime();
    if (diff !== 0) return diff;
    return a.slug.localeCompare(b.slug);
  });
  const index = chronological.findIndex((p) => p.file === current.file);
  if (index === -1) return {};
  return {
    prev: index > 0 ? chronological[index - 1] : undefined,
    next: index < chronological.length - 1 ? chronological[index + 1] : undefined,
  };
}

export function groupPostsByYear(): Array<{ year: number; posts: PostEntry[] }> {
  const map = new Map<number, PostEntry[]>();
  for (const post of sortedPosts) {
    const bucket = map.get(post.year) ?? [];
    bucket.push(post);
    map.set(post.year, bucket);
  }
  return [...map.entries()]
    .sort((a, b) => b[0] - a[0])
    .map(([year, list]) => ({ year, posts: list }));
}

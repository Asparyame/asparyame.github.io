import { sortedPosts } from "../lib/posts";

export function GET() {
  const payload = sortedPosts.map((post) => ({
    title: post.title,
    description: post.description,
    category: post.category,
    categoryTitle: post.categoryTitle,
    dateText: post.dateText,
    readingMinutes: post.readingMinutes,
    tags: post.tags,
    url: post.url,
    headings: post.headings,
    body: post.searchBody,
  }));

  return new Response(JSON.stringify(payload), {
    headers: {
      "Content-Type": "application/json; charset=utf-8",
    },
  });
}

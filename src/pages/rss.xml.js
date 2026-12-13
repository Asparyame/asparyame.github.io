import rss from "@astrojs/rss";
import { SITE_DESCRIPTION, SITE_TITLE } from "../consts";
import { sortedPosts } from "../lib/posts";

export async function GET(context) {
  return rss({
    title: SITE_TITLE,
    description: SITE_DESCRIPTION,
    site: context.site ?? "https://asparyame.github.io",
    items: sortedPosts.map((post) => ({
      title: post.title,
      description: post.description || post.searchBody.slice(0, 140),
      pubDate: post.date,
      link: post.url,
    })),
  });
}

const CALLOUT_LABELS = {
  note: "NOTE",
  tip: "TIP",
  important: "IMPORTANT",
  warning: "WARNING",
  caution: "CAUTION",
};

const CALLOUT_REGEX = /^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:[ \t]*\r?\n)?/i;

function escapeHtml(value) {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function walk(node, visitor) {
  if (!node || typeof node !== "object") return;
  visitor(node);
  if (Array.isArray(node.children)) {
    for (let i = 0; i < node.children.length; i += 1) {
      walk(node.children[i], visitor);
    }
  }
}

export function remarkMermaid() {
  return (tree) => {
    walk(tree, (node) => {
      if (!Array.isArray(node.children)) return;
      for (let i = 0; i < node.children.length; i += 1) {
        const child = node.children[i];
        if (child?.type === "code" && child.lang === "mermaid") {
          node.children[i] = {
            type: "html",
            value: `<div class="mermaid-block"><div class="mermaid">${escapeHtml(child.value)}</div></div>`,
          };
        }
      }
    });
  };
}

export function remarkGithubCallouts() {
  return (tree) => {
    walk(tree, (node) => {
      if (node?.type !== "blockquote" || !Array.isArray(node.children) || node.children.length === 0) {
        return;
      }

      const firstParagraph = node.children[0];
      if (firstParagraph?.type !== "paragraph" || !Array.isArray(firstParagraph.children) || firstParagraph.children.length === 0) {
        return;
      }

      const firstText = firstParagraph.children[0];
      if (firstText?.type !== "text" || typeof firstText.value !== "string") {
        return;
      }

      const match = firstText.value.match(CALLOUT_REGEX);
      if (!match) return;

      const calloutType = match[1].toLowerCase();
      const remaining = firstText.value.slice(match[0].length);

      if (remaining.length > 0) {
        firstText.value = remaining;
      } else {
        firstParagraph.children.shift();
        if (firstParagraph.children[0]?.type === "break") {
          firstParagraph.children.shift();
        }
        if (firstParagraph.children.length === 0) {
          node.children.shift();
        }
      }

      node.data = {
        ...node.data,
        hName: "aside",
        hProperties: {
          className: ["callout", `callout-${calloutType}`],
        },
      };

      node.children.unshift({
        type: "paragraph",
        data: {
          hProperties: {
            className: ["callout-title"],
          },
        },
        children: [
          {
            type: "text",
            value: CALLOUT_LABELS[calloutType],
          },
        ],
      });
    });
  };
}

export function rehypeWrapTables() {
  return (tree) => {
    walk(tree, (node) => {
      if (!Array.isArray(node.children)) return;
      if (node.type === "element" && node.properties?.className?.includes("table-wrapper")) {
        return;
      }
      for (let i = 0; i < node.children.length; i += 1) {
        const child = node.children[i];
        if (child?.type === "element" && child.tagName === "table") {
          node.children[i] = {
            type: "element",
            tagName: "div",
            properties: { className: ["table-wrapper"] },
            children: [child],
          };
        }
      }
    });
  };
}


(() => {
  "use strict";
  const ENTITIES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const ALLOWED_TAGS = "p br strong em del h1 h2 h3 h4 h5 h6 ul ol li blockquote pre code a hr table thead tbody tr th td".split(" ");
  const escapeHtml = (v) => String(v).replace(/[&<>"']/g, (c) => ENTITIES[c]);
  const parser = window.marked && new window.marked.Marked({
    gfm: true, breaks: true, async: false,
    renderer: { html: ({ text }) => escapeHtml(text), image: ({ text }) => escapeHtml(text || "[图片]") },
  });

  function render(target, text, sources = [], onSource = () => {}) {
    const content = String(text || "");
    target.classList.remove("markdown-content");
    if (parser && window.DOMPurify?.isSupported) {
      try {
        const fragment = window.DOMPurify.sanitize(parser.parse(content), {
          RETURN_DOM_FRAGMENT: true,
          ALLOWED_TAGS,
          ALLOWED_ATTR: ["href", "title", "start", "align"],
          ALLOW_DATA_ATTR: false,
          ALLOW_ARIA_ATTR: false,
        });
        for (const link of fragment.querySelectorAll("a")) {
          const href = link.getAttribute("href");
          let safe = false;
          try { safe = Boolean(href) && ["https:", "http:", "mailto:"].includes(new URL(href, location.href).protocol); } catch {}
          if (!safe) { link.replaceWith(...link.childNodes); continue; }
          link.target = "_blank";
          link.rel = "noopener noreferrer";
        }
        for (const table of fragment.querySelectorAll("table")) {
          const wrapper = Object.assign(document.createElement("div"), { className: "markdown-table" });
          table.replaceWith(wrapper);
          wrapper.appendChild(table);
        }
        target.replaceChildren(fragment);
        target.classList.add("markdown-content");
      } catch {
        target.textContent = content;
      }
    } else {
      target.textContent = content;
    }

    const byNumber = new Map(
      (Array.isArray(sources) ? sources : [])
        .filter((i) => i && Number.isSafeInteger(i.number) && i.number > 0 && Number.isSafeInteger(i.chunk_id) && i.chunk_id > 0)
        .map((i) => [i.number, i]),
    );
    if (!byNumber.size) return;
    const walker = document.createTreeWalker(target, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) if (!walker.currentNode.parentElement.closest("pre, code, a, button")) nodes.push(walker.currentNode);
    for (const node of nodes) {
      const frag = document.createDocumentFragment();
      for (const part of node.textContent.split(/(\[\d+\])/g)) {
        const match = part.match(/^\[(\d+)]$/);
        const source = match && byNumber.get(Number(match[1]));
        if (!source) { frag.appendChild(document.createTextNode(part)); continue; }
        const btn = Object.assign(document.createElement("button"), { type: "button", className: "citation-ref", textContent: part });
        btn.setAttribute("aria-label", `查看参考依据 ${source.number}`);
        btn.addEventListener("click", () => onSource(source));
        frag.appendChild(btn);
      }
      node.replaceWith(frag);
    }
  }
  window.PawHelpMarkdown = Object.freeze({ render });
})();

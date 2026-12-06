"use strict";
(() => {
  const ADMIN_TOKEN_KEY = "pawhelp.adminToken";
  const customerPage = location.pathname === "/";
  const pages = customerPage
    ? [["/", "买家客服前台"], ["/rag-eval", "检索评测与运营后台 ↗"]]
    : [["/kb", "知识库"], ["/review", "知识审核"], ["/topics", "主题分布"], ["/rag-eval", "检索评测"], ["/observability", "用量与成本"], ["/acceptance", "分类模型"]];

  const el = (spec, props, ...children) => {
    const [tag, ...cls] = spec.split(".");
    const n = document.createElement(tag || "div");
    if (cls.length) n.className = cls.join(" ");
    const isProps = props && typeof props === "object" && !Array.isArray(props) && !(props instanceof Node);
    if (!isProps && props !== undefined) children.unshift(props);
    if (isProps) {
      for (const [k, v] of Object.entries(props)) {
        if (v === undefined) continue;
        if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2), v);
        else if (k.includes("-") || k === "closedby") n.setAttribute(k, String(v));
        else n[k] = v;
      }
    }
    n.append(...children.flat().filter((c) => c != null && c !== false));
    return n;
  };

  const readToken = () => { try { return (sessionStorage.getItem(ADMIN_TOKEN_KEY) || "").trim(); } catch { return ""; } };
  const writeToken = (val) => {
    const v = String(val || "").trim();
    try { if (v) sessionStorage.setItem(ADMIN_TOKEN_KEY, v); else sessionStorage.removeItem(ADMIN_TOKEN_KEY); } catch {}
  };

  function attachDialogLightDismiss(dialog) {
    if ("closedBy" in HTMLDialogElement.prototype) return;
    const outside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressed = false;
    dialog.addEventListener("pointerdown", (e) => { pressed = outside(e); });
    dialog.addEventListener("pointerup", (e) => { if (pressed && outside(e)) dialog.close(); });
  }

  function buildTokenDialog(updateTrigger) {
    const apply = (v) => { writeToken(v); updateTrigger(); dialog.close(); location.reload(); };
    const input = el("input", { type: "password", autocomplete: "off", "aria-label": "管理员访问密钥", placeholder: "请输入管理员访问密钥" });
    const dialog = el("dialog.console-token-dialog", { closedby: "any", "aria-labelledby": "consoleTokenHeading" },
      el("form", { method: "dialog", onsubmit: (e) => { e.preventDefault(); apply(input.value); } },
        el("h2", { id: "consoleTokenHeading" }, "管理后台访问凭证"),
        el("p.muted", "本机同源访问自动免密；在线公开演示环境默认开放只读浏览，维护人员可输入管理员密钥解锁写操作。"),
        input,
        el("div.console-token-actions",
          el("button", { type: "button", onclick: () => dialog.close() }, "取消"),
          el("button", { type: "button", onclick: () => apply("") }, "清除凭证"),
          el("button.primary", { type: "submit" }, "保存并刷新"))));
    attachDialogLightDismiss(dialog);
    document.body.append(dialog);
    return { open() { input.value = readToken(); dialog.showModal(); input.focus(); } };
  }

  document.body.classList.add(customerPage ? "customer-page" : "console-page");
  const curPath = location.pathname.replace(/\/$/, "");
  document.querySelectorAll("[data-app-navigation]").forEach((container) => {
    container.classList.add("app-nav");
    container.setAttribute("aria-label", "全局页面导航");
    container.replaceChildren(...pages.map(([path, label]) =>
      el("a", {
        href: path,
        "aria-current": curPath === path.replace(/\/$/, "") || (path !== "/" && location.pathname.startsWith(`${path}/`)) ? "page" : undefined,
      }, label)));
    if (customerPage) return;
    let modal = null;
    const tokenTrigger = el("button.console-token-button", {
      type: "button",
      onclick: () => (modal ||= buildTokenDialog(refreshLabel)).open(),
    });
    const refreshLabel = () => { tokenTrigger.textContent = readToken() ? "已配置访问凭证" : "设置访问凭证"; };
    refreshLabel();
    document.body.prepend(
      el("aside.console-sidebar", { "aria-label": "PawHelp 管理后台" },
        el("a.console-brand", { href: "/admin" }, "PawHelp"),
        el("p.console-caption", "客户服务与知识运营中心"),
        container,
        el("div.console-sidebar-bottom",
          el("a", { href: "/" }, "返回智能客服前台 ↗"),
          el("small", "官方客服运营环境"),
          tokenTrigger)));
  });
})();

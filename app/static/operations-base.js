"use strict";
(() => {
  const ADMIN_TOKEN_KEY = "pawhelp.adminToken";
  const ATTRS = new Set(["for", "role", "closedby", "autocorrect", "autocapitalize"]);
  const byId = (id) => document.getElementById(id);
  const qs = (sel, root = document) => root.querySelector(sel);
  const qsa = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const on = (id, evt, fn) => byId(id)?.addEventListener(evt, fn);
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const number = (v, d = 4, fb = "—") => (finite(v) ? v.toFixed(d) : fb);
  const fmtPct = (v, d = 1, fb = "—") => (finite(v) ? `${(v * 100).toFixed(d)}%` : fb);
  const fmtCount = (v, fb = "未提供") => (finite(v) ? v.toLocaleString("zh-CN", { maximumFractionDigits: 0 }) : fb);
  const fmtTime = (v, fb = "—", opts) => {
    const ms = v ? Date.parse(v) : NaN;
    return Number.isFinite(ms) ? new Date(ms).toLocaleString("zh-CN", opts) : fb;
  };

  function el(spec, props, ...children) {
    const [tag, ...classes] = spec.split(".");
    const n = document.createElement(tag || "div");
    if (classes.length) n.className = classes.join(" ");
    let val;
    const isProps = props && typeof props === "object" && !Array.isArray(props) && !(props instanceof Node);
    if (!isProps && props !== undefined) children.unshift(props);
    if (isProps) {
      for (const [k, v] of Object.entries(props)) {
        if (v === undefined) continue;
        if (k === "cls") { if (v) n.className = n.className ? `${n.className} ${v}` : v; }
        else if (k === "value") val = v;
        else if (k === "dataset") for (const [dk, dv] of Object.entries(v)) { if (dv != null) n.dataset[dk] = String(dv); }
        else if (k === "style") Object.assign(n.style, v);
        else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2), v);
        else if (k.includes("-") || ATTRS.has(k)) { if (v != null) n.setAttribute(k, String(v)); }
        else n[k] = v;
      }
    }
    for (const c of children.flat(Infinity)) if (c != null && c !== false) n.append(c instanceof Node ? c : String(c));
    if (val !== undefined) n.value = val;
    return n;
  }

  const node = (tag, text, cls) => el(tag, cls ? { cls } : {}, text);
  const btn = (text, onclick, extra) =>
    el("button", { type: "button", ...(typeof extra === "string" ? { cls: extra } : extra), ...(onclick ? { onclick } : {}) }, text);
  const pill = (text, cls = "") => el("span.pill", cls ? { cls } : {}, text);
  const empty = (target, text, cls = "empty", tag = "div") => target.replaceChildren(el(tag, { cls }, text));
  const setText = (id, v) => { const t = byId(id); if (t) t.textContent = v; };
  const setTexts = (map) => { for (const [id, v] of Object.entries(map)) setText(id, v); };
  const progressTrack = (ratio, trackCls, fillCls = "", { tag = "span", fillTag = "span" } = {}) =>
    el(tag, { cls: trackCls, "aria-hidden": "true" },
      el(fillTag, { cls: fillCls, style: { width: `${Math.min(1, Math.max(0, finite(ratio) ? ratio : 0)) * 100}%` } }));
  const syncPressed = (buttons, isActive, toggleActive = false) =>
    buttons.forEach((b) => {
      const active = Boolean(isActive(b));
      if (toggleActive) b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    });

  const getAdminToken = () => { try { return (sessionStorage.getItem(ADMIN_TOKEN_KEY) || "").trim(); } catch { return ""; } };
  const setAdminToken = (token) => {
    const v = String(token || "").trim();
    try { if (v) sessionStorage.setItem(ADMIN_TOKEN_KEY, v); else sessionStorage.removeItem(ADMIN_TOKEN_KEY); } catch {}
  };
  const adminHeaders = (extra = {}) => {
    const token = getAdminToken();
    return { "X-PawHelp-Local-Admin": "1", ...(token ? { "X-Admin-Token": token } : {}), ...extra };
  };
  async function readError(res, fallback) {
    let data = null;
    try { data = await res.json(); } catch {}
    const d = data?.detail;
    return typeof d === "string" ? d : d?.message || fallback;
  }
  async function api(path, method = "GET", body) {
    const res = await fetch(path, {
      method, cache: "no-store", headers: adminHeaders({ "Content-Type": "application/json" }),
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (!res.ok) throw new Error(await readError(res, `服务请求异常（状态码 ${res.status}）`));
    try { return await res.json(); } catch { return null; }
  }
  async function busy(button, work) {
    button.disabled = true;
    try { await work(); }
    catch (err) { setText("status", err.message); setText("detailStatus", err.message); }
    finally { button.disabled = false; }
  }

  function table(headers, rows, { ariaLabel, emptyCell = "—", numCols = [] } = {}) {
    const nums = new Set(numCols);
    return el("table", ariaLabel ? { "aria-label": ariaLabel } : {},
      el("thead", el("tr", headers.map((h, i) => el("th", { scope: "col", cls: nums.has(i) ? "num-col" : "" }, h)))),
      el("tbody", rows.map((row) => {
        const isObj = row && !Array.isArray(row);
        return el("tr", isObj && row.cls ? { cls: row.cls } : {},
          (isObj ? row.cells : row).map((c, i) =>
            c instanceof HTMLTableCellElement ? c : el("td", { cls: nums.has(i) ? "number" : "" }, c ?? emptyCell)));
      })));
  }

  function wireRovingToolbar(toolbar) {
    if (!toolbar || "focusGroup" in HTMLElement.prototype) return;
    const items = qsa("button", toolbar);
    if (!items.length) return;
    const setActive = (t) => items.forEach((b) => { b.tabIndex = b === t ? 0 : -1; });
    setActive(items[0]);
    toolbar.addEventListener("focusin", ({ target }) => { if (items.includes(target)) setActive(target); });
    toolbar.addEventListener("keydown", (e) => {
      const i = items.indexOf(document.activeElement);
      if (i === -1) return;
      const d = getComputedStyle(toolbar).direction === "rtl" ? -1 : 1;
      const next = { ArrowRight: (i + d + items.length) % items.length, ArrowLeft: (i - d + items.length) % items.length, Home: 0, End: items.length - 1 }[e.key];
      if (next != null) { e.preventDefault(); items[next].focus(); }
    });
  }

  window.PawHelpOperations = {
    byId, qs, qsa, on, el, node, btn, pill, empty, setText, setTexts, progressTrack, syncPressed,
    finite, number, fmtPct, fmtCount, fmtTime, readError, api, busy, table, wireRovingToolbar,
    adminHeaders, getAdminToken, setAdminToken,
  };
})();

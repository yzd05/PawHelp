"use strict";

const { execFileSync, spawn } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const ROOT = path.resolve(__dirname, "..", "..", "..", "..");
const RUNTIME_ROOT = path.join(ROOT, ".runtime", "verify");
const EVIDENCE_ROOT = path.join(ROOT, ".scratch", "verification");

function parseArgs(argv) {
  const [cmd, ...rest] = argv.slice(2);
  const opts = { cmd, profile: "default", headers: {} };
  for (let i = 0; i < rest.length; i += 1) {
    const k = rest[i];
    const v = rest[i + 1];
    if (k === "--run-id") { opts.runId = v; i += 1; }
    else if (k === "--profile") { opts.profile = v; i += 1; }
    else if (k === "--url") { opts.url = v; i += 1; }
    else if (k === "--selector") { opts.selector = v; i += 1; }
    else if (k === "--text") { opts.text = v; i += 1; }
    else if (k === "--value") { opts.value = v; i += 1; }
    else if (k === "--expr") { opts.expr = v; i += 1; }
    else if (k === "--name") { opts.name = v; i += 1; }
    else if (k === "--timeout-ms") { opts.timeoutMs = Number(v); i += 1; }
    else if (k === "--extra-header") {
      const idx = String(v).indexOf("=");
      if (idx > 0) opts.headers[v.slice(0, idx)] = v.slice(idx + 1);
      i += 1;
    }
  }
  return opts;
}

function findBrowserBinary() {
  const envCandidates = [process.env.BROWSER_BIN, process.env.CHROME_BIN, process.env.EDGE_BIN].filter(Boolean);
  for (const c of envCandidates) {
    if (fs.existsSync(c)) return c;
  }
  const cmds = ["google-chrome", "chromium", "microsoft-edge", "msedge"];
  const locator = process.platform === "win32" ? "where.exe" : "which";
  for (const cmd of cmds) {
    try {
      const out = execFileSync(locator, [cmd], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
      const first = out.split(/\r?\n/).map((l) => l.trim()).find((l) => l && fs.existsSync(l));
      if (first) return first;
    } catch (_) {}
  }
  const known = process.platform === "win32"
    ? [
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
      ]
    : ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/usr/bin/google-chrome", "/usr/bin/chromium"];
  for (const c of known) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error("No Chrome/Chromium/Edge binary found");
}

function browserStateFile(runId, profile) {
  return path.join(RUNTIME_ROOT, runId, `browser-${profile}.json`);
}

async function ensureBrowser(runId, profile) {
  const statePath = browserStateFile(runId, profile);
  if (fs.existsSync(statePath)) {
    const saved = JSON.parse(fs.readFileSync(statePath, "utf8"));
    try {
      const resp = await fetch(`http://127.0.0.1:${saved.port}/json/version`);
      if (resp.ok) return saved;
    } catch (_) {}
  }
  const runDir = path.join(RUNTIME_ROOT, runId);
  fs.mkdirSync(runDir, { recursive: true });
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), `pawhelp-cdp-${runId}-${profile}-`));
  const logPath = path.join(runDir, `browser-${profile}.log`);
  const logFd = fs.openSync(logPath, "w");
  const bin = findBrowserBinary();
  const proc = spawn(
    bin,
    [
      "--headless=new",
      "--no-sandbox",
      "--disable-gpu",
      "--disable-dev-shm-usage",
      "--disable-extensions",
      "--no-first-run",
      "--no-default-browser-check",
      "--window-size=1366,920",
      `--user-data-dir=${userDataDir}`,
      "--remote-debugging-port=0",
      "about:blank",
    ],
    { detached: true, stdio: ["ignore", logFd, logFd] },
  );
  proc.unref();
  fs.closeSync(logFd);

  const deadline = Date.now() + 15000;
  let port = null;
  while (Date.now() < deadline) {
    const text = fs.existsSync(logPath) ? fs.readFileSync(logPath, "utf8") : "";
    const m = text.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//);
    if (m) {
      port = Number(m[1]);
      break;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  if (!port) throw new Error(`Timed out waiting for headless browser DevTools port (${logPath})`);
  const info = { pid: proc.pid, port, userDataDir, profile };
  fs.writeFileSync(statePath, JSON.stringify(info, null, 2));
  return info;
}

async function withPage(runId, profile, fn) {
  const info = await ensureBrowser(runId, profile);
  const targets = await (await fetch(`http://127.0.0.1:${info.port}/json/list`)).json();
  const page = targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
  if (!page) throw new Error("No page target available in headless browser");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.addEventListener("open", () => res(), { once: true });
    ws.addEventListener("error", (e) => rej(e), { once: true });
  });
  let seq = 1;
  let loadFired = false;
  const pending = new Map();
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.method === "Page.loadEventFired") {
      loadFired = true;
    }
    if (msg.id && pending.has(msg.id)) {
      const entry = pending.get(msg.id);
      clearTimeout(entry.timer);
      pending.delete(msg.id);
      if (msg.error) entry.rej(new Error(msg.error.message));
      else entry.res(msg.result);
    }
  });
  const send = (method, params = {}) =>
    new Promise((res, rej) => {
      const id = seq++;
      const timer = setTimeout(() => {
        pending.delete(id);
        rej(new Error(`CDP timeout: ${method}`));
      }, 30000);
      pending.set(id, { res, rej, timer });
      ws.send(JSON.stringify({ id, method, params }));
    });
  const evalJs = async (expression) => {
    const out = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (out.exceptionDetails) {
      throw new Error(out.exceptionDetails.exception?.description || out.exceptionDetails.text || "JS eval error");
    }
    return out.result?.value;
  };
  try {
    await send("Page.enable");
    await send("Runtime.enable");
    await send("Network.enable");
    return await fn({
      send,
      evalJs,
      info,
      resetLoad: () => { loadFired = false; },
      didLoad: () => loadFired,
    });
  } finally {
    ws.close();
  }
}

async function main() {
  const opts = parseArgs(process.argv);
  if (opts.cmd === "check-bin") {
    console.log(JSON.stringify({ browser: findBrowserBinary() }));
    return;
  }
  if (!opts.runId) throw new Error("--run-id is required");

  if (opts.cmd === "close") {
    const statePath = browserStateFile(opts.runId, opts.profile);
    if (fs.existsSync(statePath)) {
      const saved = JSON.parse(fs.readFileSync(statePath, "utf8"));
      try {
        if (process.platform === "win32") {
          execFileSync("taskkill", ["/PID", String(saved.pid), "/T", "/F"], { stdio: "ignore" });
        } else {
          process.kill(saved.pid, "SIGTERM");
        }
      } catch (_) {}
      try { fs.rmSync(saved.userDataDir, { recursive: true, force: true }); } catch (_) {}
      try { fs.unlinkSync(statePath); } catch (_) {}
    }
    console.log(JSON.stringify({ closed: opts.profile }));
    return;
  }

  await withPage(opts.runId, opts.profile, async ({ send, evalJs, resetLoad, didLoad }) => {
    if (Object.keys(opts.headers).length > 0) {
      await send("Network.setExtraHTTPHeaders", { headers: opts.headers });
    }
    if (opts.cmd === "open") {
      resetLoad();
      await send("Page.navigate", { url: opts.url });
      const deadline = Date.now() + 15000;
      while (Date.now() < deadline) {
        if (didLoad()) {
          const ready = await evalJs("document.readyState");
          if (ready === "complete") break;
        }
        await new Promise((r) => setTimeout(r, 150));
      }
      await new Promise((r) => setTimeout(r, 1000));
      console.log(JSON.stringify({ url: await evalJs("location.href"), title: await evalJs("document.title") }));
      return;
    }
    if (opts.cmd === "click") {
      const sel = JSON.stringify(opts.selector);
      const txt = opts.text ? JSON.stringify(opts.text) : "null";
      const ok = await evalJs(`(() => {
        const nodes = Array.from(document.querySelectorAll(${sel}));
        const target = ${txt} ? nodes.find(n => (n.textContent || '').includes(${txt})) : nodes[0];
        if (!target) return false;
        target.click();
        return true;
      })()`);
      if (!ok) throw new Error(`Selector not matched: ${opts.selector} ${opts.text || ""}`);
      console.log(JSON.stringify({ clicked: opts.selector, text: opts.text || null }));
      return;
    }
    if (opts.cmd === "fill") {
      const sel = JSON.stringify(opts.selector);
      const val = JSON.stringify(opts.value ?? "");
      const ok = await evalJs(`(() => {
        const el = document.querySelector(${sel});
        if (!el) return false;
        el.focus();
        el.value = ${val};
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
        return true;
      })()`);
      if (!ok) throw new Error(`Input selector not matched: ${opts.selector}`);
      console.log(JSON.stringify({ filled: opts.selector }));
      return;
    }
    if (opts.cmd === "select") {
      const sel = JSON.stringify(opts.selector);
      const val = JSON.stringify(opts.value ?? "");
      const ok = await evalJs(`(() => {
        const el = document.querySelector(${sel});
        if (!el) return false;
        const opt = Array.from(el.options).find(o => o.value === ${val} || (o.textContent || '').trim() === ${val});
        if (!opt) return false;
        el.value = opt.value;
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
        return true;
      })()`);
      if (!ok) throw new Error(`Select option not matched: ${opts.selector} -> ${opts.value}`);
      console.log(JSON.stringify({ selected: opts.value }));
      return;
    }
    if (opts.cmd === "wait-idle") {
      const limit = Date.now() + (opts.timeoutMs || 95000);
      await new Promise((r) => setTimeout(r, 500));
      while (Date.now() < limit) {
        const st = await evalJs(`(() => ({
          status: document.querySelector('#agentStatus')?.textContent || '',
          caret: Boolean(document.querySelector('.streaming-caret')),
          picker: document.querySelectorAll('.order-choice:not(:disabled)').length,
          ticket: document.querySelectorAll('[data-ticket-preview] button:not(:disabled)').length
        }))()`);
        if (st && (st.picker > 0 || st.ticket > 0 || (st.status === '宠物智能生活馆 · 7×24 小时在线服务' && !st.caret))) {
          console.log(JSON.stringify(st));
          return;
        }
        await new Promise((r) => setTimeout(r, 400));
      }
      throw new Error("Timed out waiting for chat idle");
    }
    if (opts.cmd === "eval") {
      const val = await evalJs(opts.expr);
      console.log(JSON.stringify(val ?? null));
      return;
    }
    if (opts.cmd === "proof") {
      const dir = path.join(EVIDENCE_ROOT, opts.runId);
      fs.mkdirSync(dir, { recursive: true });
      const shot = await send("Page.captureScreenshot", { format: "png" });
      const pngPath = path.join(dir, `${opts.name}.png`);
      fs.writeFileSync(pngPath, Buffer.from(shot.data, "base64"));
      await send("Accessibility.enable");
      const ax = await send("Accessibility.getFullAXTree");
      const lines = (ax.nodes || [])
        .filter((n) => !n.ignored && (n.role?.value || n.name?.value))
        .map((n) => `[${n.role?.value || "node"}] ${n.name?.value || ""}`.trim())
        .filter((l) => l !== "[generic]" && l !== "[none]" && l !== "[InlineTextBox]");
      const ariaPath = path.join(dir, `${opts.name}.aria.txt`);
      fs.writeFileSync(ariaPath, lines.join("\n") + "\n", "utf8");
      console.log(JSON.stringify({ png: pngPath, aria: ariaPath, nodes: lines.length }));
      return;
    }
    throw new Error(`Unknown browser_ctl command: ${opts.cmd}`);
  });
}

main().catch((err) => {
  console.error(err.stack || err.message || String(err));
  process.exit(1);
});

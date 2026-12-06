"use strict";
const { execFileSync, spawn } = require("node:child_process");
const [fs, http, os, path] = ["fs", "http", "os", "path"].map((m) => require(`node:${m}`));
const ROOT = path.resolve(__dirname, ".."), BROWSER_DIR = path.join(ROOT, "tests", "browser"), UPSTREAM_PORT = 8879;
const STRICT_CSP = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const assert = (cond, msg) => { if (!cond) throw new Error(msg); };
const waitFor = async (fn, ms, step) => {
  for (const end = Date.now() + ms; Date.now() < end; ) {
    const val = await fn();
    if (val) return val;
    await sleep(step);
  }
};
function findBrowserBinary() {
  const pick = (xs) => xs.find((p) => p && fs.existsSync(p));
  const envHit = pick([process.env.BROWSER_BIN, process.env.CHROME_BIN, process.env.EDGE_BIN]);
  if (envHit) return envHit;
  const loc = process.platform === "win32" ? "where.exe" : "which";
  for (const cmd of ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "microsoft-edge-stable", "msedge"]) {
    try {
      const hit = pick(execFileSync(loc, [cmd], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).split(/\r?\n/).map((s) => s.trim()));
      if (hit) return hit;
    } catch (_) {}
  }
  const known = { win32: ["C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe", "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe", "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe"], darwin: ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"] }[process.platform] || ["/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/microsoft-edge"];
  return pick(known) || assert(false, "No headless Chromium/Chrome/Edge binary found. Set CHROME_BIN or BROWSER_BIN.");
}
function spawnUntil(cmd, args, { cwd, stream, pattern, timeoutMs, label }) {
  return new Promise((resolve, reject) => {
    const proc = spawn(cmd, args, { cwd, stdio: ["ignore", "pipe", "pipe"] });
    let buf = "", stderr = "";
    const timer = setTimeout(() => { proc.kill(); reject(new Error(`Timed out waiting for ${label}: ${stderr}`)); }, timeoutMs);
    proc.stderr.setEncoding("utf8").on("data", (c) => { stderr += c; });
    proc[stream].setEncoding("utf8").on("data", (c) => {
      const match = (buf += c).match(pattern);
      if (match) { clearTimeout(timer); resolve({ proc, match }); }
    });
    proc.once("exit", (code) => { clearTimeout(timer); reject(new Error(`${label} exited early (${code}): ${stderr}`)); });
  });
}
function startCspProxy() {
  return new Promise((resolve, reject) => {
    const proxy = http.createServer((req, res) => {
      const up = http.request({ hostname: "127.0.0.1", port: UPSTREAM_PORT, path: req.url, method: req.method, headers: { ...req.headers, host: `127.0.0.1:${UPSTREAM_PORT}` } }, async (upRes) => {
        const headers = { ...upRes.headers, "content-security-policy": STRICT_CSP, "x-content-type-options": "nosniff", "x-frame-options": "DENY", "referrer-policy": "same-origin" };
        if ((req.url || "").split("?")[0] !== "/static/chat-app.js") return upRes.pipe(res.writeHead(upRes.statusCode || 200, headers));
        const chunks = [];
        for await (const c of upRes) chunks.push(c);
        const orig = Buffer.concat(chunks).toString("utf8"), target = "})().catch(() => {";
        assert(orig.includes(target), "Expected startChat IIFE tail not found in chat-app.js");
        const { "content-length": _cl, "transfer-encoding": _te, ...h } = headers;
        const hook = "  Object.assign(window, { addMessage, renderFinalAnswer, renderStreamingText, renderHistory });\n  window.__pawhelpChatReady = true;\n" + target;
        res.writeHead(upRes.statusCode || 200, h).end(orig.replace(target, hook), "utf8");
      });
      up.on("error", (e) => res.writeHead(502).end(String(e)));
      req.pipe(up);
    });
    proxy.once("error", reject).listen(0, "127.0.0.1", () => resolve({ proxy, url: `http://127.0.0.1:${proxy.address().port}` }));
  });
}
async function connectPageCdp(port) {
  const wsUrl = await waitFor(async () => (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "page" && t.webSocketDebuggerUrl)?.webSocketDebuggerUrl, 10000, 100);
  assert(wsUrl, "No debuggable page target exposed by headless browser");
  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => { ws.addEventListener("open", res, { once: true }); ws.addEventListener("error", rej, { once: true }); });
  let nextId = 1;
  const pending = new Map(), runtimeErrors = [];
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.method === "Runtime.exceptionThrown") runtimeErrors.push(msg.params?.exceptionDetails?.exception?.description || msg.params?.exceptionDetails?.text || JSON.stringify(msg.params));
    const entry = msg.id && pending.get(msg.id);
    if (!entry) return;
    clearTimeout(entry.timer);
    pending.delete(msg.id);
    msg.error ? entry.reject(new Error(`CDP ${msg.error.message}`)) : entry.resolve(msg.result);
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = nextId++, timer = setTimeout(() => { pending.delete(id); reject(new Error(`CDP timeout calling ${method}`)); }, 20000);
    pending.set(id, { resolve, reject, timer });
    ws.send(JSON.stringify({ id, method, params }));
  });
  const evalOrThrow = async (expression) => {
    const res = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    assert(!res.exceptionDetails, res.exceptionDetails?.exception?.description || res.exceptionDetails?.text || "Unknown browser evaluation failure");
    return res.result?.value;
  };
  return { ws, send, evalOrThrow, runtimeErrors };
}
async function main() {
  const browserBin = findBrowserBinary(), userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "pawhelp-browser-"));
  let fixture, proxyInfo, browser, cdp;
  try {
    fixture = (await spawnUntil(process.execPath, [path.join(BROWSER_DIR, "markdown_server.cjs")], { cwd: ROOT, stream: "stdout", pattern: /Markdown browser fixture/, timeoutMs: 10000, label: "markdown_server.cjs" })).proc;
    proxyInfo = await startCspProxy();
    assert((await fetch(`${proxyInfo.url}/`)).headers.get("content-security-policy") === STRICT_CSP, "CSP proxy failed to attach strict Content-Security-Policy");
    const launched = await spawnUntil(browserBin, ["--headless=new", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", "--disable-extensions", "--no-first-run", "--no-default-browser-check", "--window-size=1280,900", `--user-data-dir=${userDataDir}`, "--remote-debugging-port=0", "about:blank"], { stream: "stderr", pattern: /DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//, timeoutMs: 15000, label: "DevTools port" });
    browser = launched.proc;
    cdp = await connectPageCdp(Number(launched.match[1]));
    for (const [m, p] of [["Page.enable"], ["Runtime.enable"], ["Page.addScriptToEvaluateOnNewDocument", { source: "window.__cspViolations=[];window.addEventListener('securitypolicyviolation',e=>window.__cspViolations.push(`${e.violatedDirective}:${e.blockedURI||'inline'}`));" }], ["Page.navigate", { url: `${proxyInfo.url}/` }]]) await cdp.send(m, p);
    if (!await waitFor(() => cdp.evalOrThrow("document.readyState === 'complete' && window.__pawhelpChatReady === true && typeof renderHistory === 'function'"), 10000, 50)) throw new Error(`Timed out waiting for chat-app.js initialization: ${await cdp.evalOrThrow("JSON.stringify({ href: location.href, readyState: document.readyState, warning: document.querySelector('.init-warning')?.textContent, viol: window.__cspViolations })")}; errors=${JSON.stringify(cdp.runtimeErrors)}`);
    const evalFile = (f) => cdp.evalOrThrow(fs.readFileSync(path.join(BROWSER_DIR, f), "utf8"));
    const staticRes = await evalFile("markdown_assertions.js"), streamRes = await evalFile("markdown_stream_assertions.js"), violations = await cdp.evalOrThrow("window.__cspViolations");
    assert(staticRes && staticRes.passed === 14, `Unexpected markdown_assertions.js result: ${JSON.stringify(staticRes)}`);
    assert(streamRes && Array.isArray(streamRes.passed) && streamRes.passed.length === 3, `Unexpected markdown_stream_assertions.js result: ${JSON.stringify(streamRes)}`);
    assert(Array.isArray(violations) && violations.length === 0, `CSP violations recorded during browser checks: ${JSON.stringify(violations)}`);
    console.log(`Browser Markdown/XSS/CSP checks: ${staticRes.passed + streamRes.passed.length} assertions passed (${staticRes.passed} static + ${streamRes.passed.length} stream), 0 CSP violations.`);
  } finally {
    for (const fn of [() => cdp?.ws?.close(), () => browser?.kill(), () => proxyInfo?.proxy?.close(), () => fixture?.kill()]) try { fn(); } catch (_) {}
    await sleep(150);
    try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch (_) {}
  }
}
main().catch((err) => { console.error(err?.stack || String(err)); process.exit(1); });

"use strict";
(async function startChat() {
  await window.PawHelpStorage.prepare();
  const $ = (id) => document.getElementById(id);
  const el = (spec, props, ...children) => {
    const [tag, ...cls] = spec.split(".");
    const n = document.createElement(tag || "div");
    if (cls.length) n.className = cls.join(" ");
    const isProps = props && typeof props === "object" && !Array.isArray(props) && !(props instanceof Node);
    if (!isProps && props !== undefined) children.unshift(props);
    if (isProps) {
      for (const [k, v] of Object.entries(props)) {
        if (v === undefined) continue;
        if (k === "cls") { if (v) n.className = n.className ? `${n.className} ${v}` : v; }
        else if (k === "dataset") Object.assign(n.dataset, v);
        else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2), v);
        else if (k.includes("-")) { if (v != null) n.setAttribute(k, String(v)); }
        else n[k] = v;
      }
    }
    for (const c of children.flat(Infinity)) if (c != null && c !== false) n.append(c instanceof Node ? c : String(c));
    return n;
  };

  const [pageMain, messages, form, input, sendButton, agentStatus, conversationPreview, sourceModal, ticketModal, refundModal] =
    ["chatPageMain", "messages", "chatForm", "messageInput", "sendButton", "agentStatus", "conversationPreview", "sourceModal", "ticketModal", "refundModal"].map($);

  const DEFAULT_AGENT_STATUS = "宠物智能生活馆 · 7×24 小时在线服务";
  const KEYS = { uid: "pawhelp.userId", cid: "pawhelp.conversationId", fb: "pawhelp.messageFeedback.server" };
  const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
  const ORDER_ID_RE = /^\d{4,20}$/;
  const SUPPORTS_FIELD_SIZING = typeof window.CSS?.supports === "function" && window.CSS.supports("field-sizing", "content");
  const QUICK_PROMPTS = [
    ["📦 订单物流", "查询我的订单与物流进度", "多笔订单自动弹出小票点选核对", "帮我查询一下我的订单和最新物流进度"],
    ["🔄 退换政策", "7 天无理由退货的运费规则", "按官方售后条款回答，附原文依据", "7天无理由退货，退回的运费谁出？"],
    ["📋 登记工单", "商品破损登记专属售后工单", "写操作自动生成确认小票防误提", "订单 1001 收到的猫爬架立柱有破损，请帮我登记一个售后工单处理"],
    ["🛡️ 服务边界", "咨询未开通的上门洗护服务", "超纲问题诚实拒答并提供人工兜底", "请问你们店支持预约师傅上门给猫咪洗澡美容吗？"],
  ];
  const TOOL_ACTION_COPY = Object.fromEntries(
    [
      [["query_order", "查询订单", "查询订单详情"], ["正在核对订单信息…", "已核对订单信息", "订单信息暂未同步"]],
      [["query_logistics", "查询物流", "查询物流轨迹"], ["正在同步实时物流…", "已同步实时物流", "物流轨迹暂未获取"]],
      [["query_faq", "查询常见问题"], ["正在查阅服务指南…", "已查阅服务指南", "服务指南暂未命中"]],
      [["query_product", "查询商品"], ["正在核实商品库存…", "已核实商品库存", "商品信息暂未同步"]],
      [["query_warranty", "查询保修"], ["正在核查保修权益…", "已核查保修权益", "保修信息暂未同步"]],
      [["query_return_progress", "查询退货进度"], ["正在查询退换进度…", "已同步退换货进度", "退换进度暂未同步"]],
      [["create_ticket", "创建人工工单"], ["正在登记服务工单…", "已登记专属工单", "工单登记未完成"]],
    ].flatMap(([keys, [running, succeeded, failed]]) => keys.map((k) => [k, { running, succeeded, failed }])),
  );

  const storedUid = localStorage.getItem(KEYS.uid);
  const userId = storedUid && UUID_RE.test(storedUid) ? storedUid : crypto.randomUUID();
  const storedCid = localStorage.getItem(KEYS.cid);
  let conversationId = storedCid && /^\d+$/.test(storedCid) && Number.isSafeInteger(Number(storedCid)) && Number(storedCid) > 0 ? Number(storedCid) : null;
  let isStreaming = false;
  let activeController = null;
  let conversationEpoch = 0;
  let activeTicketPreview = null;
  let sourceTrigger = null;
  localStorage.setItem(KEYS.uid, userId);

  const contextStatus = window.PawHelpContextStatus.create({
    element: $("contextCompressionStatus"), userId, getContext: () => ({ id: conversationId, epoch: conversationEpoch }),
  });
  window.addEventListener("pagehide", (e) => { if (!e.persisted) contextStatus.stop(); });
  window.addEventListener("pageshow", (e) => { if (e.persisted) contextStatus.refresh(); });

  class PublicFacingError extends Error {}
  const convUrl = (cid, suffix) => `/v1/conversations/${encodeURIComponent(cid)}/${suffix}`;
  const userFetch = (url, opts = {}) => fetch(url, { ...opts, headers: { "X-Demo-User-Id": userId, ...(opts.headers || {}) } });
  const syncBackgroundInert = () => { if (pageMain) pageMain.inert = !sourceModal.hidden || !ticketModal.hidden || !refundModal.hidden; };
  const scrollToLatest = () => { messages.scrollTop = messages.scrollHeight; };

  function resizeInput() {
    if (!SUPPORTS_FIELD_SIZING) {
      input.style.overflowY = "hidden";
      input.style.height = "auto";
      input.style.height = `${Math.min(Math.max(input.scrollHeight, 50), 126)}px`;
      input.style.overflowY = input.scrollHeight > 126 ? "auto" : "hidden";
    }
    sendButton.disabled = isStreaming || !input.value.trim();
  }

  const resetIdleUi = () => { agentStatus.textContent = DEFAULT_AGENT_STATUS; resizeInput(); input.focus(); scrollToLatest(); };

  function addMessage(role, content = "", state = "normal") {
    const copy = el("div.message-copy", content);
    const traces = el("div.tool-traces");
    const timing = role === "assistant" ? el("div.generation-meta", { hidden: true, "aria-live": "off" }) : null;
    const feedback = el("div.message-feedback");
    const actions = el("div.suggested-actions");
    const bubble = el("div.message", copy, traces, timing, feedback, actions);
    const row = el("div.message-row", { cls: `${role}${state === "error" ? " error" : ""}` },
      role === "assistant" ? el("span.mini-avatar", { "aria-hidden": "true" }, "喵") : null, bubble);
    messages.appendChild(row);
    scrollToLatest();
    return { row, bubble, copy, traces, timing, feedback, actions, badges: new Map() };
  }

  const readFeedback = () => {
    try { const v = JSON.parse(localStorage.getItem(KEYS.fb) || "{}"); return v && typeof v === "object" && !Array.isArray(v) ? v : {}; }
    catch { return {}; }
  };

  function renderFeedback(assistant, messageId) {
    if (!Number.isSafeInteger(messageId) || messageId < 1) return;
    const current = readFeedback()[String(messageId)];
    assistant.feedback.replaceChildren(
      ...[["up", "👍", "解答有帮助"], ["down", "👎", "解答没有帮助"]].map(([value, label, aria]) =>
        el("button.feedback-button", {
          type: "button", cls: current === value ? "selected" : "", "aria-label": aria, disabled: Boolean(current),
          onclick: async () => {
            if (readFeedback()[String(messageId)]) return;
            const cid = conversationId;
            assistant.feedback.querySelectorAll("button").forEach((b) => { b.disabled = true; });
            try {
              const res = await userFetch(convUrl(cid, `messages/${encodeURIComponent(messageId)}/feedback`), {
                method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ vote: value }),
              });
              if (!res.ok) throw new Error("feedback failed");
              localStorage.setItem(KEYS.fb, JSON.stringify({ ...readFeedback(), [String(messageId)]: (await res.json()).feedback }));
              renderFeedback(assistant, messageId);
            } catch {
              renderFeedback(assistant, messageId);
              assistant.feedback.appendChild(el("span.feedback-label", "评价暂未保存，请稍后重试"));
            }
          },
        }, label)),
      ...(current ? [el("span.feedback-label", current === "down" ? "已记录您的反馈，我们会尽快跟进完善" : "感谢您的认可")] : []));
  }

  function closeSourceModal() {
    sourceModal.hidden = true;
    syncBackgroundInert();
    if (sourceTrigger?.isConnected) sourceTrigger.focus();
    sourceTrigger = null;
  }

  async function openSource(source) {
    sourceTrigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    sourceModal.hidden = false;
    syncBackgroundInert();
    $("sourceMeta").textContent = `参考依据 [${source.number}] · 正在加载…`;
    $("sourceQuestion").textContent = $("sourceAnswer").textContent = "";
    $("sourceClose").focus();
    try {
      const res = await fetch(`/v1/knowledge/chunks/${encodeURIComponent(source.chunk_id)}`);
      if (!res.ok) throw new Error("source unavailable");
      const c = await res.json();
      $("sourceMeta").textContent = c.section_path
        ? (c.category && !c.section_path.startsWith(c.category) ? `${c.category} · ${c.section_path}` : c.section_path)
        : c.category || `参考依据 [${source.number}]`;
      $("sourceQuestion").textContent = c.questions || "";
      $("sourceAnswer").textContent = c.answer || "";
    } catch {
      $("sourceMeta").textContent = `参考依据 [${source.number}]`;
      $("sourceAnswer").textContent = "参考内容暂时无法读取，请稍后重试。";
    }
  }

  function renderFinalAnswer(assistant, text, sources, messageId) {
    if (window.PawHelpMarkdown) window.PawHelpMarkdown.render(assistant.copy, text, sources, openSource);
    else assistant.copy.textContent = String(text || "");
    renderFeedback(assistant, messageId);
  }

  function errorMessage(payload, fallback) {
    const d = payload?.detail;
    if (typeof d === "string") return d;
    if (d?.message) return d.message;
    if (d?.code === "context_budget_exceeded") return "当前消息内容较长，建议精简描述或点击右上角“新建会话”继续提问，原有历史记录仍会为您保留。";
    return fallback;
  }

  async function readErrorPayload(res, fallback) {
    let payload = null;
    try { payload = await res.json(); } catch {}
    return new PublicFacingError(errorMessage(payload, fallback));
  }

  function formatHkTime(utcValue, withYear, fallback) {
    const d = utcValue ? new Date(utcValue) : null;
    if (!d || Number.isNaN(d.getTime())) return fallback;
    return new Intl.DateTimeFormat("zh-CN", {
      timeZone: "Asia/Hong_Kong", hourCycle: "h23", ...(withYear ? { year: "numeric" } : {}),
      month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
    }).format(d);
  }

  function createModalForm({ prefix, focusId, fallback, onOpen, buildRequest, formatSuccess }) {
    const [modal, formEl, errorEl, submitBtn, cancelBtn, focusEl] = [`${prefix}Modal`, `${prefix}Form`, `${prefix}Error`, `${prefix}Submit`, `${prefix}Cancel`, focusId].map($);
    let pending = null;
    let submitting = false;
    const close = () => {
      if (submitting) return;
      modal.hidden = true;
      syncBackgroundInert();
      formEl.reset();
      errorEl.hidden = true;
      const btn = pending?.button;
      pending = null;
      if (btn?.isConnected && !btn.disabled) btn.focus();
    };
    const open = (ctx) => {
      pending = ctx;
      formEl.reset();
      onOpen?.(ctx);
      errorEl.hidden = true;
      modal.hidden = false;
      syncBackgroundInert();
      focusEl.focus();
    };
    formEl.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!pending || submitting) return;
      const req = buildRequest(pending);
      if (req.error) { errorEl.textContent = req.error; errorEl.hidden = false; return req.focus.focus(); }
      const action = pending;
      submitting = true;
      submitBtn.disabled = cancelBtn.disabled = true;
      errorEl.hidden = true;
      try {
        const res = await fetch(req.url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(req.body) });
        if (!res.ok) throw await readErrorPayload(res, fallback);
        const data = await res.json();
        submitting = false;
        action.button.disabled = true;
        close();
        addMessage("assistant", formatSuccess(data));
      } catch (err) {
        errorEl.textContent = err instanceof PublicFacingError ? err.message : fallback;
        errorEl.hidden = false;
      } finally {
        submitting = false;
        submitBtn.disabled = cancelBtn.disabled = false;
      }
    });
    cancelBtn.addEventListener("click", close);
    modal.addEventListener("click", (e) => { if (e.target === modal) close(); });
    return { open, close, isSubmitting: () => submitting };
  }

  const ticketDialog = createModalForm({
    prefix: "ticket", focusId: "ticketType", fallback: "工单暂时无法提交，请稍后重试；您填写的内容已为您保留。",
    buildRequest: (a) => {
      const type = $("ticketType").value;
      const description = $("ticketDescription").value.trim();
      return !type || !description
        ? { error: "请选择反馈类别并填写具体问题描述。", focus: type ? $("ticketDescription") : $("ticketType") }
        : { url: convUrl(a.conversationId, "tickets"), body: { user_id: userId, message_id: a.messageId, ticket_type: type, description } };
    },
    formatSuccess: (t) => `已为您登记服务工单：${t.ticket_no}（${t.status}），提交时间：${formatHkTime(t.created_at, true, "刚刚")}。专属客服将尽快为您跟进。`,
  });

  const refundDialog = createModalForm({
    prefix: "refund", focusId: "refundReason", fallback: "退款申请暂时无法提交，请稍后重试；您填写的说明已为您保留。",
    onOpen: ({ orderId }) => { $("refundOrder").value = `订单 ${orderId}`; },
    buildRequest: (a) => {
      const reason = $("refundReason").value;
      return !reason
        ? { error: "请选择退款原因。", focus: $("refundReason") }
        : { url: convUrl(a.conversationId, "refund-requests"), body: { user_id: userId, message_id: a.messageId, order_id: a.orderId, reason, description: $("refundDescription").value.trim() || null } };
    },
    formatSuccess: (r) => `退款申请已提交：${r.request_no}（${r.status}），提交时间：${formatHkTime(r.created_at, true, "刚刚")}。售后专员审核通过后将为您原路退回。`,
  });

  function renderSuggestedActions(assistant, actions, messageId, relatedOrderId = null) {
    assistant.actions.replaceChildren();
    if (!Array.isArray(actions) || !Number.isSafeInteger(messageId)) return;
    for (const action of ["转人工", "建工单", "申请退款"]) {
      if (!actions.includes(action) || (action === "申请退款" && !ORDER_ID_RE.test(String(relatedOrderId)))) continue;
      const button = el("button.suggested-action", {
        type: "button",
        onclick: () => {
          if (action === "转人工") {
            button.disabled = true;
            button.textContent = "已呼叫专席";
            addMessage("assistant", "正在为您呼叫值班售后专员（当前排队第 1 位）…\n当前为在线作品演示环境，暂未接入真人坐席；您可直接点击「建工单」留下具体诉求，系统将为您生成专属跟进单号。");
          } else if (action === "申请退款") {
            if (Number.isSafeInteger(conversationId) && ORDER_ID_RE.test(String(relatedOrderId))) refundDialog.open({ conversationId, messageId, orderId: relatedOrderId, button });
          } else if (Number.isSafeInteger(conversationId) && conversationId >= 1) {
            ticketDialog.open({ conversationId, messageId, button });
          }
        },
      }, action);
      assistant.actions.appendChild(button);
    }
  }

  const showTyping = (a) => a.copy.replaceChildren(el("span.typing-dots", { "aria-label": "正在输入" }, el("i"), el("i"), el("i")));

  function renderStreamingText(assistant, text) {
    if (window.PawHelpMarkdown) window.PawHelpMarkdown.render(assistant.copy, text);
    else assistant.copy.textContent = text;
    assistant.copy.appendChild(el("span.streaming-caret", { "aria-hidden": "true" }));
    scrollToLatest();
  }

  function toolBadgeText(label, status, name) {
    const key = typeof name === "string" && TOOL_ACTION_COPY[name] ? name : String(label || "").replace(/（MCP.*?）|\(MCP.*?\)/g, "").trim();
    const p = TOOL_ACTION_COPY[key];
    if (p) return status === "succeeded" ? `✓ ${p.succeeded}` : status === "failed" ? `！${p.failed}` : `↻ ${p.running}`;
    const clean = key || "服务查询";
    return status === "succeeded" ? `✓ 已完成${clean}` : status === "failed" ? `！${clean}暂未完成` : `↻ 正在${clean}…`;
  }

  function updateToolTracePresentation(assistant) {
    const count = assistant.badges.size;
    if (!count) { assistant.traces.classList.remove("reported"); return assistant.traces.replaceChildren(); }
    assistant.traces.classList.add("reported");
    let toggle = assistant.traces.querySelector(".tool-trace-toggle");
    if (count > 3 && !toggle) {
      toggle = el("button.tool-trace-toggle", { type: "button", onclick: () => { assistant.traceExpanded = !assistant.traceExpanded; updateToolTracePresentation(assistant); scrollToLatest(); } });
    }
    if (toggle) {
      assistant.traces.appendChild(toggle);
      toggle.hidden = count <= 3;
      toggle.textContent = assistant.traceExpanded ? "收起服务记录" : `查看全部 ${count} 项服务记录`;
    }
    let idx = 0;
    for (const badge of assistant.badges.values()) badge.hidden = count > 3 && !assistant.traceExpanded && idx++ >= 3;
  }

  function upsertToolBadge(assistant, callId, label, status, name = "") {
    if (typeof callId !== "string" || !callId || typeof label !== "string" || !label) return;
    const safe = ["running", "succeeded", "failed"].includes(status) ? status : "running";
    let badge = assistant.badges.get(callId);
    if (!badge) { badge = el("span.tool-badge"); assistant.badges.set(callId, badge); assistant.traces.appendChild(badge); }
    badge.dataset.label = label;
    badge.dataset.name = name || "";
    badge.className = `tool-badge ${safe}`;
    badge.textContent = toolBadgeText(label, safe, name);
    updateToolTracePresentation(assistant);
    scrollToLatest();
  }

  function markRunningBadgesFailed(assistant) {
    for (const b of assistant.badges.values()) {
      if (b.classList.contains("running")) { b.className = "tool-badge failed"; b.textContent = toolBadgeText(b.dataset.label, "failed", b.dataset.name); }
    }
  }

  function renderWelcome() {
    activeTicketPreview = null;
    messages.replaceChildren(el("p.day-label", "今天"));
    addMessage("assistant",
      "您好，欢迎来到 PawHelp 宠物智能生活馆，我是客服小喵 🐾\n订单物流追踪、智能设备排障寄修、退换货政策或售后工单登记都可以交给我，点选下方快捷贴纸或左侧订单即可一键发起咨询：").row.id = "welcomeGreeting";
    messages.appendChild(el("div.suggestions", { id: "suggestions" }, QUICK_PROMPTS.map(([tag, title, desc, prompt]) =>
      el("button.suggestion", { type: "button", onclick: () => sendMessage(prompt) },
        el("span.suggestion-tag", tag), el("strong.suggestion-title", title), el("span.suggestion-desc", desc)))));
    scrollToLatest();
  }

  function parseEventBlock(block) {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split(/\r?\n/)) {
      if (!line || line.startsWith(":")) continue;
      const c = line.indexOf(":");
      const field = c === -1 ? line : line.slice(0, c);
      const raw = c === -1 ? "" : line.slice(c + 1);
      const val = raw.startsWith(" ") ? raw.slice(1) : raw;
      if (field === "event") eventName = val;
      if (field === "data") dataLines.push(val);
    }
    if (!dataLines.length) return null;
    try { return { event: eventName, data: JSON.parse(dataLines.join("\n")) }; }
    catch { throw new PublicFacingError("网络响应出现波动，请重新发送试试。"); }
  }

  async function readEventStream(response, onEvent) {
    if (!response.body) throw new PublicFacingError("当前环境暂不支持实时消息流，请刷新重试。");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    const emit = (raw) => { const p = parseEventBlock(raw); if (p) onEvent(p.event, p.data); };
    const drain = (flush = false) => {
      if (flush) buf += decoder.decode();
      let m;
      while ((m = buf.match(/\r?\n\r?\n/))) { emit(buf.slice(0, m.index)); buf = buf.slice(m.index + m[0].length); }
      if (flush && buf.trim()) { emit(buf); buf = ""; }
    };
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      drain();
    }
    drain(true);
  }

  const startOperation = () => { activeController?.abort(); return { controller: (activeController = new AbortController()), epoch: conversationEpoch }; };
  const isCurrentOperation = (op) => op.epoch === conversationEpoch && activeController === op.controller && !op.controller.signal.aborted;
  const finishOperation = (op) => { if (activeController === op.controller) activeController = null; };

  function applyToolTrace(assistant, trace) {
    for (const i of Array.isArray(trace) ? trace : []) {
      if (i && typeof i === "object") upsertToolBadge(assistant, i.call_id || i.tool_call_id, i.label, i.status, i.name || "");
    }
    updateToolTracePresentation(assistant);
  }

  function renderHistory(history) {
    messages.replaceChildren(el("p.day-label", "今天"));
    let latestUserText = "";
    for (const item of history) {
      if (!item || !["user", "assistant"].includes(item.role)) continue;
      const rendered = addMessage(item.role, typeof item.content === "string" ? item.content : "");
      if (item.role === "user" && typeof item.content === "string") latestUserText = item.content;
      if (item.role === "assistant") {
        applyToolTrace(rendered, item.tool_trace);
        renderFinalAnswer(rendered, item.content, item.sources, item.id);
        renderSuggestedActions(rendered, item.suggested_actions, item.id, item.related_order_id);
      }
    }
    if (!history.length) return renderWelcome();
    conversationPreview.textContent = latestUserText || "已恢复当前对话";
    scrollToLatest();
  }

  let conversationListEpoch = 0;
  async function refreshConversationList() {
    const epoch = ++conversationListEpoch;
    try {
      const res = await userFetch("/api/conversations");
      if (!res.ok) return;
      const rows = await res.json();
      if (epoch !== conversationListEpoch || !Array.isArray(rows)) return;
      $("conversationList").replaceChildren(...rows.filter((r) => Number.isSafeInteger(r.id) && r.id >= 1).map((row) => {
        const t = formatHkTime(row.created_at, false, "");
        return el("button.session-button", { type: "button", "aria-current": row.id === conversationId ? "true" : "false", onclick: () => switchConversation(row.id) },
          el("span.session-title", row.preview || "新咨询"), el("small", t ? `${t} · ${row.status || "咨询中"}` : `服务单 #${row.id}`));
      }));
      return rows;
    } catch {}
  }

  async function refreshConversationTitle() {
    const rows = await refreshConversationList();
    if (rows?.some((r) => r.id === conversationId && !r.title)) setTimeout(refreshConversationList, 3000);
  }

  function resetSession(nextId) {
    activeTicketPreview = null;
    ticketDialog.close();
    refundDialog.close();
    closeSourceModal();
    conversationEpoch += 1;
    activeController?.abort();
    activeController = null;
    conversationId = nextId;
    contextStatus.refresh();
    if (nextId == null) localStorage.removeItem(KEYS.cid);
    else localStorage.setItem(KEYS.cid, String(nextId));
  }

  async function switchConversation(id) {
    if (ticketDialog.isSubmitting() || refundDialog.isSubmitting() || isStreaming || id === conversationId) return;
    resetSession(id);
    input.value = "";
    messages.replaceChildren();
    await hydrateConversation();
    refreshConversationList();
  }

  async function hydrateConversation() {
    if (!conversationId) return renderWelcome();
    const cid = conversationId;
    const op = startOperation();
    isStreaming = true;
    agentStatus.textContent = "正在同步对话记录…";
    resizeInput();
    try {
      const res = await userFetch(convUrl(cid, "messages"), { signal: op.controller.signal });
      if (!isCurrentOperation(op)) return;
      if (res.status === 404) return renderWelcome();
      if (!res.ok) throw await readErrorPayload(res, `加载对话记录失败（${res.status}）`);
      let history;
      try { history = await res.json(); } catch { throw new PublicFacingError("对话记录加载异常，请刷新重试。"); }
      if (!Array.isArray(history)) throw new PublicFacingError("对话记录加载异常，请刷新重试。");
      if (!isCurrentOperation(op)) return;
      const saved = readFeedback();
      for (const m of history) if (m.feedback) saved[String(m.id)] = m.feedback;
      localStorage.setItem(KEYS.fb, JSON.stringify(saved));
      renderHistory(history);
      activeTicketPreview = null;
      for (const [suffix, key, render] of [["pending-order", "selection", renderOrderSelection], ["pending-ticket", "confirmation", renderTicketConfirmation]]) {
        const pRes = await userFetch(convUrl(cid, suffix), { signal: op.controller.signal });
        if (pRes.ok && isCurrentOperation(op)) {
          const pending = await pRes.json();
          if (pending.pending && pending[key]) render(addMessage("assistant"), pending[key]);
        }
      }
    } catch (error) {
      if (error.name === "AbortError" || !isCurrentOperation(op)) return;
      renderWelcome();
      addMessage("assistant", error instanceof PublicFacingError ? error.message : "对话暂时无法恢复，请稍后刷新重试。", "error");
    } finally {
      if (isCurrentOperation(op)) { finishOperation(op); isStreaming = false; resetIdleUi(); }
    }
  }

  const orderStatusModifier = (s) => {
    const v = String(s || "");
    return v.includes("签收") || v.includes("完成") ? "delivered" : v.includes("待") || v.includes("处理") ? "pending" : "";
  };

  function renderOrderSelection(assistant, payload) {
    assistant.copy.textContent = payload.message || "为您找到以下订单，请点选需要处理的订单小票：";
    const choices = el("div.order-choice-list");
    for (const o of Array.isArray(payload.orders) ? payload.orders : []) {
      if (!o || !ORDER_ID_RE.test(String(o.order_id))) continue;
      const status = o.status_label || "处理中";
      const timeText = o.delivered_at ? `签收时间：${formatHkTime(o.delivered_at, true, "刚刚")}`
        : o.created_at ? `下单时间：${formatHkTime(o.created_at, true, "刚刚")}` : `单号 ${o.order_id}`;
      choices.appendChild(el("button.order-choice", { type: "button", onclick: () => resumeSelectedOrder(o.order_id, payload.message_id, choices) },
        el("span.order-receipt-head", el("span.order-receipt-id", o.label || `订单号 #${o.order_id}`), el("span.order-status-stamp", { cls: orderStatusModifier(status) }, status)),
        el("span.order-receipt-body", el("strong.order-product-name", o.item || o.product || "PawHelp 宠物智能生活馆商品"), el("span.order-amount", `¥${o.amount || "—"}`)),
        el("span.order-receipt-foot", el("small.order-receipt-time", timeText), el("span.order-receipt-cta", "选择此订单 →"))));
    }
    assistant.actions.replaceChildren(choices);
    scrollToLatest();
  }

  function renderTicketConfirmation(assistant, payload) {
    activeTicketPreview = payload;
    assistant.copy.textContent = "已为您整理好服务工单小票，核对无误后点击“确认提交”即可生效：";
    const card = el("div.order-choice-list", { dataset: { ticketPreview: payload.proposal_id } },
      el("div.ticket-receipt-head", el("span", "📋 服务工单确认小票"), el("span.ticket-receipt-tag", `${payload.ticket_type || "售后"}工单`)),
      el("p.ticket-preview-description", `诉求详情：${payload.description}`),
      el("div.ticket-confirm-actions", [["取消", false, "secondary"], ["确认提交工单", true, "primary"]].map(([text, confirmed, variant]) =>
        el("button.ticket-confirm-btn", { type: "button", cls: variant, onclick: () => resumeTicketConfirmation(payload, confirmed, card) }, text))));
    assistant.actions.replaceChildren(card);
    scrollToLatest();
  }

  function createGenerationTimer(assistant) {
    if (!assistant?.timing) return null;
    const t0 = performance.now();
    let tFirst = null;
    let stage = "正在思考与检索";
    let settled = false;
    const fmt = (ms) => `${Math.max(0.1, ms / 1000).toFixed(1)}s`;
    const renderLive = () => {
      if (settled) return;
      const now = performance.now();
      assistant.timing.hidden = false;
      assistant.timing.classList.add("live");
      assistant.timing.textContent = tFirst === null ? `⏱ ${stage} · ${fmt(now - t0)}` : `⚡ 首字 ${fmt(tFirst - t0)} · 逐字生成中 ${fmt(now - t0)}`;
    };
    const stop = (hidden, text) => {
      if (settled) return;
      settled = true;
      window.clearInterval(timerId);
      assistant.timing.hidden = hidden;
      assistant.timing.classList.remove("live");
      assistant.timing.textContent = text;
    };
    renderLive();
    const timerId = window.setInterval(renderLive, 100);
    return {
      onToolStatus() { if (!settled && tFirst === null) { stage = "正在核对订单与规则"; renderLive(); } },
      onToken() { if (!settled && tFirst === null) { tFirst = performance.now(); agentStatus.textContent = "正在逐字生成回复…"; renderLive(); } },
      finish(s) {
        const clientTotal = performance.now() - t0;
        const total = Number.isFinite(s?.total_ms) ? Math.max(clientTotal, s.total_ms) : clientTotal;
        const ttft = tFirst !== null ? tFirst - t0 : (Number.isFinite(s?.ttft_ms) ? s.ttft_ms : total);
        stop(false, total - ttft >= 120 ? `⚡ 首字 ${fmt(ttft)} · 总耗时 ${fmt(total)}` : `⚡ 响应耗时 ${fmt(total)}`);
      },
      cancel: () => stop(true, ""),
    };
  }

  async function consumeChatResponse(response, assistant, op) {
    let text = "";
    let completed = false;
    const timer = createGenerationTimer(assistant);
    try {
      await readEventStream(response, (event, data) => {
        if (!isCurrentOperation(op)) return;
        if (event === "conversation" && Number.isSafeInteger(data.conversation_id) && data.conversation_id > 0) {
          const changed = conversationId !== data.conversation_id;
          conversationId = data.conversation_id;
          if (changed) contextStatus.refresh();
          localStorage.setItem(KEYS.cid, String(conversationId));
          refreshConversationList();
        } else if (event === "tool_status") {
          timer?.onToolStatus();
          upsertToolBadge(assistant, data.call_id, data.label, data.status, data.name || "");
        } else if (event === "token") {
          if (data.content) timer?.onToken();
          text += data.content ?? "";
          renderStreamingText(assistant, text);
        } else if (event === "order_selection" || event === "ticket_confirmation") {
          timer?.cancel();
          (event === "order_selection" ? renderOrderSelection : renderTicketConfirmation)(assistant, data);
          completed = true;
        } else if (event === "done") {
          text = data.content ?? text;
          renderFinalAnswer(assistant, text, data.sources, data.message_id);
          applyToolTrace(assistant, data.tool_trace);
          renderSuggestedActions(assistant, data.suggested_actions, data.message_id, data.related_order_id);
          timer?.finish(data.timing_ms);
          completed = true;
          contextStatus.refresh();
          refreshConversationTitle();
        } else if (event === "error") {
          timer?.cancel();
          throw new PublicFacingError(data.message || "客服小喵刚刚忙线了，请稍后再试一下。");
        }
      });
      if (!completed) throw new PublicFacingError("消息传输中断，请重新发送试试。");
    } catch (error) { timer?.cancel(); throw error; }
  }

  async function runStreamTurn({ url, body, statusText, badStatus, fallbackMsg, markErrorRow = true, lockEl, onSuccess, onFinally }) {
    const btns = lockEl ? lockEl.querySelectorAll("button") : [];
    btns.forEach((b) => { b.disabled = true; });
    isStreaming = true;
    if (statusText) agentStatus.textContent = statusText;
    const assistant = addMessage("assistant");
    showTyping(assistant);
    const op = startOperation();
    try {
      const res = await fetch(url, {
        method: "POST", headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify(body), signal: op.controller.signal,
      });
      if (!isCurrentOperation(op)) return;
      if (!res.ok) throw typeof badStatus === "function" ? await badStatus(res) : new PublicFacingError(badStatus);
      await consumeChatResponse(res, assistant, op);
      onSuccess?.();
    } catch (error) {
      if (error.name === "AbortError" || !isCurrentOperation(op)) return;
      markRunningBadgesFailed(assistant);
      if (markErrorRow) assistant.row.classList.add("error");
      assistant.copy.textContent = error instanceof PublicFacingError ? error.message : fallbackMsg;
      btns.forEach((b) => { b.disabled = false; });
    } finally {
      if (isCurrentOperation(op)) { finishOperation(op); isStreaming = false; onFinally?.(); }
    }
  }

  function resumeTicketConfirmation(payload, confirmed, card) {
    if (isStreaming || !conversationId || activeTicketPreview?.proposal_id !== payload.proposal_id) return;
    return runStreamTurn({
      url: convUrl(conversationId, "confirm-ticket"),
      body: { user_id: userId, message_id: payload.message_id, proposal_id: payload.proposal_id, confirmed },
      badStatus: "该工单确认小票已处理或已过期，请刷新核对。",
      fallbackMsg: "确认请求未成功送达，请刷新页面核对，系统不会重复建单。",
      markErrorRow: false, lockEl: card,
      onSuccess: () => {
        if (activeTicketPreview?.proposal_id === payload.proposal_id) activeTicketPreview = null;
        card.replaceChildren(el("p", confirmed ? "✓ 已提交工单确认，处理结果请见上方回复。" : "已取消本次工单登记。"));
      },
      onFinally: resizeInput,
    });
  }

  function resumeSelectedOrder(orderId, messageId, choices) {
    if (isStreaming || !conversationId) return;
    addMessage("user", `已选择订单 ${orderId}`);
    return runStreamTurn({
      url: convUrl(conversationId, "select-order"),
      body: { user_id: userId, order_id: orderId, message_id: messageId },
      statusText: "正在核对订单与物流状态…",
      badStatus: "该订单选择已过期，请重新告诉我您的诉求。",
      fallbackMsg: "订单查询暂时遇到问题，请重试。", lockEl: choices,
      onFinally: () => { agentStatus.textContent = DEFAULT_AGENT_STATUS; input.focus(); },
    });
  }

  function sendMessage(text) {
    if (isStreaming || !text.trim()) return;
    if (activeTicketPreview) return addMessage("assistant", "请先在上方工单确认小票中点击“确认提交”或“取消”，再继续发送新问题哦。");
    $("welcomeGreeting")?.remove();
    $("suggestions")?.remove();
    const normalized = text.trim();
    addMessage("user", normalized);
    conversationPreview.textContent = normalized;
    input.value = "";
    isStreaming = true;
    resizeInput();
    return runStreamTurn({
      url: "/v1/chat/stream",
      body: { user_id: userId, conversation_id: conversationId, message: normalized },
      statusText: "正在为您查询解答…",
      badStatus: (res) => readErrorPayload(res, `服务请求失败（${res.status}）`),
      fallbackMsg: "网络连接异常，请稍后再试。",
      onFinally: resetIdleUi,
    });
  }

  form.addEventListener("submit", (e) => { e.preventDefault(); sendMessage(input.value); });
  input.addEventListener("input", resizeInput);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) return;
      form.requestSubmit();
    }
  });
  $("newChatButton").addEventListener("click", () => {
    if (ticketDialog.isSubmitting() || refundDialog.isSubmitting()) return;
    resetSession(null);
    renderWelcome();
    conversationPreview.textContent = "随时为您解答订单与售后问题";
    isStreaming = false;
    resetIdleUi();
    refreshConversationList();
  });
  $("sourceClose").addEventListener("click", closeSourceModal);
  sourceModal.addEventListener("click", (e) => { if (e.target === sourceModal) closeSourceModal(); });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (!sourceModal.hidden) closeSourceModal();
    if (!ticketModal.hidden) ticketDialog.close();
    if (!refundModal.hidden) refundDialog.close();
  });

  function buildOrderQuickPrompt(o) {
    const id = String(o.order_id || "").trim();
    const product = String(o.item || o.product || "商品").trim();
    if (o.status === "shipped") return `帮我查一下订单 ${id}（${product}）的最新物流进度`;
    if (o.status === "delivered") return `我的订单 ${id}（${product}）已经签收了，想咨询一下退换货或保修规则`;
    return `帮我查看一下订单 ${id}（${product}）的当前状态`;
  }

  async function refreshOwnedOrders() {
    const section = $("sidebarOrdersSection");
    const list = $("sidebarOrderList");
    if (!section || !list) return;
    try {
      const res = await userFetch("/v1/orders");
      if (!res.ok) return;
      const rows = await res.json();
      if (!Array.isArray(rows) || !rows.length) return;
      const rank = (s) => (s === "shipped" ? 0 : s === "delivered" ? 1 : 2);
      list.replaceChildren(...[...rows].sort((a, b) => rank(a.status) - rank(b.status)).slice(0, 4)
        .filter((o) => o && ORDER_ID_RE.test(String(o.order_id)))
        .map((o) => {
          const st = o.status_label || "处理中";
          return el("button.sidebar-order-item", { type: "button", onclick: () => sendMessage(buildOrderQuickPrompt(o)) },
            el("span.sidebar-order-top", el("strong", o.item || o.product || `订单 #${o.order_id}`), el("span.order-status-stamp", { cls: orderStatusModifier(st) }, st)),
            el("small", `单号 #${o.order_id} · ¥${o.amount || "—"}`));
        }));
      section.hidden = list.childElementCount === 0;
    } catch {}
  }

  resizeInput();
  hydrateConversation();
  refreshConversationList();
  refreshOwnedOrders();
})().catch(() => {
  const warning = Object.assign(document.createElement("p"), { className: "init-warning", textContent: "页面服务初始化未完成，请刷新页面后重试。" });
  warning.setAttribute("role", "alert");
  document.body.prepend(warning);
  document.querySelectorAll("form input, form textarea, form select, form button").forEach((el) => { el.disabled = true; });
});

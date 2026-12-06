"use strict";
(() => {
  const { byId, qs, qsa, on, el, btn, pill, empty, table, setText, setTexts, syncPressed, wireRovingToolbar, adminHeaders, readError } =
    window.PawHelpOperations;

  const CONTENT_TYPE_LABELS = { policy: "政策条款", faq: "商品 FAQ", manual: "售后手册", conversation: "会话问答" };
  const STATUS_META = {
    done: { label: "已就绪", tone: "done" }, pending: { label: "待建索引", tone: "pending" },
    failed: { label: "索引异常", tone: "failed" }, deleting: { label: "清理中", tone: "deleting" },
  };
  const STRATEGY_LABELS = { hybrid_rerank: "混合 + Rerank", hybrid: "混合 RRF", dense: "向量检索", bm25: "BM25 关键词" };
  const MANUAL_KINDS = new Set(["manual", "manual_markdown", "batch", "legacy"]);
  const resolveSourceMeta = (row) => {
    if (String(row.source_path || "").startsWith("review:") || row.source_kind === "review") return { label: "审核入库", tone: "done" };
    if (row.source_kind === "markdown") return { label: "官方文档", tone: "sky" };
    if (row.source_kind === "conversation") return { label: "对话提取", tone: "brand" };
    if (MANUAL_KINDS.has(row.source_kind)) return { label: "人工录入", tone: "" };
    if (row.source_kind === "faq_table") return { label: "历史导入", tone: "" };
    return row.source_kind ? { label: "补充知识", tone: "" } : null;
  };

  const statusButtons = qsa("[data-chunk-status]");
  let chunks = [];
  let chunkPage = 1;
  let chunkTotalPages = 1;
  let editingId = null;
  let toastTimer = null;

  wireRovingToolbar(qs(".segmented-toolbar"));

  const setTag = (id, text, cls) => { const n = byId(id); n.textContent = text; n.className = cls; };
  function showToast(message, error = false, duration = 4200) {
    clearTimeout(toastTimer);
    const toast = byId("toast");
    toast.textContent = message;
    toast.classList.toggle("error", error);
    toast.classList.remove("hidden");
    toastTimer = setTimeout(() => toast.classList.add("hidden"), duration);
  }

  async function api(path, method = "GET", body) {
    const res = await fetch(path, {
      method, cache: "no-store", headers: adminHeaders({ "Content-Type": "application/json" }),
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (!res.ok) throw new Error(await readError(res, `请求失败（${res.status}）`));
    try { return await res.json(); } catch { return null; }
  }

  async function withButton(button, loadingText, idleText, work) {
    button.disabled = true;
    if (loadingText) button.textContent = loadingText;
    try { await work(); }
    catch (error) { showToast(error.message, true); }
    finally { button.disabled = false; if (idleText) button.textContent = idleText; }
  }

  const refreshChunksAndOverview = async (page) => { await loadChunks(page); await loadOverview(); };
  const tableMessage = (target, message, colSpan) => target.replaceChildren(el("tr", el("td", { colSpan }, message)));

  function renderKnowledgeCard(row, kind = "chunk-card", editable = false) {
    const src = resolveSourceMeta(row);
    const st = row.vectorize_status && (STATUS_META[row.vectorize_status] || { label: "状态未知", tone: "" });
    return el("article", { cls: `${kind}${row.is_key_clause ? " is-key-clause" : ""}` },
      el("div.card-header-row",
        el("div.card-meta",
          row.id ? pill(`#${row.id}`, "id-pill") : null,
          pill(row.category || "未分类"),
          row.content_type ? pill(CONTENT_TYPE_LABELS[row.content_type] || "客服知识") : null,
          src ? pill(src.label, src.tone) : null,
          st ? pill(st.label, st.tone) : null,
          row.is_key_clause ? pill("关键条款", "pending") : null,
          typeof row.score === "number" ? pill(`相关度 ${row.score.toFixed(4)}`, "done") : null),
        row.section_path ? el("span.card-section-path", row.section_path) : null),
      el("h3.card-title", row.questions),
      el("p.card-answer", row.answer),
      editable && row.id ? el("div.card-actions", btn("编辑", () => startEdit(row)), btn("删除", () => deleteChunk(row), "danger")) : null);
  }

  function resetManualForm() {
    byId("manualForm").reset();
    editingId = null;
    setText("manualSubmit", "＋ 保存知识条目");
    setTag("editorModeBadge", "单条录入", "tag");
    byId("cancelEdit").classList.add("hidden");
  }

  function startEdit(row) {
    const form = byId("manualForm");
    editingId = row.id;
    form.elements.category.value = row.category || "";
    form.elements.content_type.value = row.content_type || "manual";
    form.elements.questions.value = row.questions || "";
    form.elements.answer.value = row.answer || "";
    form.elements.section_path.value = row.section_path || "";
    form.elements.is_key_clause.checked = Boolean(row.is_key_clause);
    setText("manualSubmit", `保存修改并更新索引 #${row.id}`);
    setTag("editorModeBadge", `正在编辑 #${row.id}`, "tag tag-pink");
    byId("cancelEdit").classList.remove("hidden");
    form.scrollIntoView({ behavior: "smooth", block: "center" });
    form.elements.questions.focus();
  }

  async function deleteChunk(row) {
    if (!confirm(`确认删除知识条目 #${row.id}？原文与向量索引将一并移除。`)) return;
    try {
      await api(`/v1/knowledge/chunks/${row.id}`, "DELETE");
      if (editingId === row.id) resetManualForm();
      showToast(`知识条目 #${row.id} 已删除`);
      await refreshChunksAndOverview();
    } catch (error) { showToast(error.message, true); }
  }

  async function loadMaterials() {
    const list = byId("materialList");
    try {
      const materials = await api("/v1/knowledge/materials");
      const total = materials.reduce((sum, r) => sum + r.chunk_count, 0);
      setTexts({ materialCount: materials.length, materialSummary: `${materials.length} 篇知识文档 · 共 ${total} 条知识块` });
      if (!materials.length) return tableMessage(list, "文档目录下暂无可导入的官方知识文档。", 8);
      list.replaceChildren(...materials.map((m) => el("tr",
        el("td.doc-path", m.path),
        el("td", pill(CONTENT_TYPE_LABELS[m.content_type] || "知识文档", "sky")),
        [m.character_count.toLocaleString("zh-CN"), m.line_count.toLocaleString("zh-CN"), String(m.chunk_count), String(m.key_clause_count)].map((v) => el("td.number", v)),
        el("td", m.table_chunk_count ? `表格块 ${m.table_chunk_count}` : `${m.chunk_count} 节`),
        el("td", btn("预览切块", () => previewMaterial(m.path))))));
    } catch (error) { tableMessage(list, error.message, 8); showToast(error.message, true); }
  }

  async function previewMaterial(path) {
    const drawer = byId("previewDrawer");
    const previewList = byId("previewList");
    if (drawer) drawer.open = true;
    setTag("previewCount", `正在读取 ${path}`, "tag tag-amber");
    empty(previewList, "正在按章节结构切分知识块…");
    drawer?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    try {
      const drafts = await api("/v1/knowledge/preview", "POST", { path });
      setTag("previewCount", `${path} · ${drafts.length} 条知识块`, "tag tag-sky");
      if (!drafts.length) return empty(previewList, "该知识文档未生成知识块。");
      previewList.replaceChildren(...drafts.map((d) => {
        const card = renderKnowledgeCard(d, "preview-card");
        if (d.is_key_clause) card.classList.add("key");
        return card;
      }));
    } catch (error) { setTag("previewCount", "预览失败", "tag tag-pink"); empty(previewList, error.message); showToast(error.message, true); }
  }

  async function loadOverview() {
    try {
      const r = await api("/v1/knowledge/overview");
      setTexts({
        materialCount: r.materials, chunkCount: r.mysql_total, pendingCount: r.pending_total, milvusCount: r.milvus_total ?? "离线",
        vectorPending: r.pending_total, vectorDone: r.done_total, vectorMilvus: r.milvus_total ?? "—", vectorCollection: r.milvus_collection,
      });
      const elCons = byId("consistencyCount");
      const card = elCons.closest(".metric");
      card?.classList.remove("state-ok", "state-warn");
      const [statusText, cardCls, tagText, tagCls] =
        r.dual_write_consistent === null ? ["向量服务离线", "", "索引服务未连接", "tag"]
          : r.dual_write_consistent ? ["索引状态正常", "state-ok", "索引状态正常", "tag tag-lime"]
            : [r.pending_total > 0 ? "待建立索引" : "索引需同步", "state-warn", r.pending_total > 0 ? `${r.pending_total} 条待建索引` : "索引需同步", "tag tag-amber"];
      elCons.textContent = statusText;
      if (cardCls) card?.classList.add(cardCls);
      setTag("dualWriteTag", tagText, tagCls);
      const drift = byId("calibrationDrift");
      drift.textContent = "上次门控校准后，人工录入、审核入库或对话提取的知识发生变更，相关性分布可能偏移，建议重新核对校准。";
      drift.classList.toggle("hidden", r.calibration_entries_changed !== true);
    } catch (error) { showToast(error.message, true); }
  }

  async function loadMiningStats() {
    try {
      const r = await api("/v1/knowledge/mining/stats");
      setTexts({ miningUnprocessed: r.unprocessed_conversations, miningExtracted: r.extracted, miningKept: r.kept, miningDiscarded: r.discarded, miningBatches: r.batches });
    } catch (error) { showToast(error.message, true); }
  }

  const markdownPayload = () => {
    const v = new FormData(byId("markdownForm"));
    return { markdown: v.get("markdown"), content_type: v.get("content_type"), vectorize_after: v.get("vectorize_after") === "on" };
  };

  function renderMarkdownPreview(result) {
    byId("markdownSummary").replaceChildren(
      pill(`共 ${result.total} 条知识块`, "sky"), pill(`表格块 ${result.table_block_count}`),
      pill(`关键条款 ${result.key_clause_count}`, result.key_clause_count ? "pending" : ""),
      pill(`库内重复 ${result.duplicate_count}`, result.duplicate_count ? "pending" : "done"),
      pill(`可入库 ${result.ingestible_count}`, "done"));
    const preview = byId("markdownPreview");
    if (!result.items.length) return empty(preview, "没有生成可导入的知识块。");
    preview.replaceChildren(table(["序号", "章节路径", "真实问法", "标准答案", "字数", "核验状态"],
      result.items.map((item, i) => ({
        cls: item.duplicate ? "duplicate" : "",
        cells: [
          String(i + 1), item.section_path || "未标章节", item.questions, item.answer, String(item.answer.length),
          [item.is_key_clause ? "关键条款" : "", item.is_table_block ? "表格块" : "", item.duplicate ? "重复跳过" : "可入库"].filter(Boolean).join(" · "),
        ],
      })), { numCols: [0, 4] }));
  }

  async function previewManualMarkdown() {
    const payload = markdownPayload();
    if (!String(payload.markdown || "").trim()) return showToast("请先粘贴 Markdown 正文", true);
    empty(byId("markdownPreview"), "正在切分知识块并核验重复…");
    try { renderMarkdownPreview(await api("/v1/knowledge/preview-markdown", "POST", payload)); }
    catch (error) { empty(byId("markdownPreview"), error.message); showToast(error.message, true); }
  }

  function renderChunks() {
    const list = byId("chunkList");
    const kw = (byId("chunkKeyword")?.value || "").trim().toLocaleLowerCase();
    const visible = kw ? chunks.filter((r) => [r.category, r.questions, r.answer, r.section_path].some((f) => f && String(f).toLocaleLowerCase().includes(kw))) : chunks;
    if (!visible.length) return empty(list, kw ? "本页没有匹配该关键词的知识条目。" : "当前筛选条件下暂无知识条目。");
    list.replaceChildren(...visible.map((r) => renderKnowledgeCard(r, "chunk-card", true)));
  }

  const syncStatusToolbar = (value) => { byId("statusFilter").value = value; syncPressed(statusButtons, (b) => (b.dataset.chunkStatus || "") === value); };

  async function loadChunks(requestedPage = chunkPage) {
    try {
      const params = new URLSearchParams({ page: String(requestedPage), page_size: byId("pageSize").value });
      if (byId("statusFilter").value) params.set("status", byId("statusFilter").value);
      const r = await api(`/v1/knowledge/chunks?${params}`);
      if (requestedPage > r.total_pages) return loadChunks(r.total_pages);
      chunks = r.items;
      chunkPage = r.page;
      chunkTotalPages = r.total_pages;
      setTexts({ chunkCount: r.all_total, pendingCount: r.pending_total, vectorDone: r.done_total, vectorPending: r.pending_total, pageSummary: `第 ${chunkPage} / ${chunkTotalPages} 页 · 共 ${r.total} 条` });
      byId("prevPage").disabled = chunkPage <= 1;
      byId("nextPage").disabled = chunkPage >= chunkTotalPages;
      renderChunks();
    } catch (error) { empty(byId("chunkList"), error.message); showToast(error.message, true); }
  }

  const bindAction = (id, confirmMsg, busyText, idleText, work) => on(id, "click", (e) => {
    if (confirmMsg && !confirm(confirmMsg)) return;
    withButton(e.currentTarget, busyText, idleText, work);
  });

  on("jumpToCreate", "click", () => { byId("manualEditor")?.scrollIntoView({ behavior: "smooth", block: "start" }); byId("manualCategory")?.focus(); });
  on("manualForm", "submit", (e) => {
    e.preventDefault();
    const v = new FormData(e.currentTarget);
    withButton(qs("button[type=submit]", e.currentTarget), "", "", async () => {
      const row = await api(editingId ? `/v1/knowledge/chunks/${editingId}` : "/v1/knowledge/chunks", editingId ? "PUT" : "POST", {
        category: v.get("category"), questions: v.get("questions"), answer: v.get("answer"),
        section_path: v.get("section_path") || null, content_type: v.get("content_type"), is_key_clause: v.get("is_key_clause") === "on",
      });
      const wasEditing = editingId !== null;
      resetManualForm();
      showToast(wasEditing ? `知识条目 #${row.id} 已保存并更新索引` : `知识条目 #${row.id} 已入库 · ${STATUS_META[row.vectorize_status]?.label || "已保存"}`);
      await refreshChunksAndOverview(wasEditing ? chunkPage : 1);
    });
  });
  on("cancelEdit", "click", resetManualForm);
  on("fillMarkdownExample", "click", () => {
    byId("markdownInput").value = "# 发票与开票\n\n## 开票时效\n\n订单完成后 30 天内可申请开票，平台在收到申请后 3 个工作日内开出电子发票。\n\n> [!IMPORTANT]\n> 超过申请期限请联系人工客服处理。\n\n## 可开票类型\n\n| 类型 | 开票内容 |\n|---|---|\n| 电子普票 | 商品明细或办公用品 |\n| 电子专票 | 需补齐纳税人识别号 |";
  });
  on("clearMarkdown", "click", () => { byId("markdownForm").reset(); byId("markdownSummary").replaceChildren(); byId("markdownPreview").replaceChildren(); });
  on("previewMarkdown", "click", previewManualMarkdown);
  on("markdownForm", "submit", (e) => {
    e.preventDefault();
    withButton(byId("ingestMarkdown"), "正在查重并导入…", "确认导入", async () => {
      const r = await api("/v1/knowledge/ingest-markdown", "POST", markdownPayload());
      showToast(`入库 ${r.inserted} 条知识块，跳过重复 ${r.skipped_duplicates} 条，拦截冲突 ${r.skipped_conflicts} 条，建立索引 ${r.vectorized} 条`);
      await previewManualMarkdown();
      await refreshChunksAndOverview(1);
    });
  });
  bindAction("mineConversationsButton", "将调用上游模型从已结束的客服会话中抽取一批知识候选并核验去重，是否继续？", "正在提取并去重入库…", "提取下一批对话知识", async () => {
    const r = await api("/v1/knowledge/mining/run", "POST", { confirm_external_model_usage: true, vectorize_after: byId("mineVectorize").checked });
    showToast(`已分析 ${r.conversations} 段客服会话：提炼候选 ${r.extracted} 条，采纳 ${r.kept} 条，过滤 ${r.discarded} 条，建立索引 ${r.vectorized} 条`);
    await loadMiningStats();
    await refreshChunksAndOverview(1);
  });
  bindAction("syncMaterialsButton", "确认同步当前官方知识文档？仅更新官方文档生成的知识块，人工录入、审核入库与对话提取知识将保留。", "正在同步文档并建立索引…", "同步官方文档", async () => {
    const r = await api("/v1/knowledge/sync-materials", "POST", {});
    const synced = `同步完成：替换 ${r.replaced} 条，写入 ${r.ingested} 条，建立索引 ${r.vectorized} 条`;
    if (r.recheck_unavailable) showToast(`${synced}。保留的 ${r.rechecked} 条补充知识暂未完成冲突复核，请稍后重试。`, true, 12000);
    else if (r.flagged.length) showToast(`${synced}。保留的知识中有 ${r.flagged.length} 条存在冲突需处理：\n${r.flagged.map((f) => `#${f.chunk_id} ${f.message}`).join("\n")}`, true, 20000);
    else showToast(`${synced}，保留的 ${r.rechecked} 条补充知识复查无冲突`);
    await refreshChunksAndOverview();
    await loadMaterials();
  });
  bindAction("vectorizeButton", "", "正在补齐索引…", "补齐待建索引", async () => {
    const r = await api("/v1/knowledge/vectorize-pending", "POST", {});
    showToast(r.vectorized ? `已为 ${r.vectorized} 条知识块建立向量索引` : "所有知识块索引均已就绪");
    await refreshChunksAndOverview();
  });
  on("searchForm", "submit", async (e) => {
    e.preventDefault();
    const button = qs("button[type=submit]", e.currentTarget);
    const v = new FormData(e.currentTarget);
    const results = byId("searchResults");
    button.disabled = true;
    setText("searchMeta", "正在执行检索测试…");
    empty(results, "正在召回相关知识块…");
    try {
      const r = await api("/v1/knowledge/search", "POST", { query: v.get("query"), strategy: v.get("strategy"), top_k: Number(v.get("top_k")) });
      const syn = r.synonyms.length ? ` · 同义词扩展：${r.synonyms.join("、")}` : "";
      setText("searchMeta", `${STRATEGY_LABELS[r.strategy] || r.strategy} · 标准问法：${r.normalized_query}${syn} · ${r.confident ? "证据置信度通过" : "未达采信阈值"}`);
      if (!r.matches.length) return empty(results, "未召回到达到相似度阈值的知识块。");
      results.replaceChildren(...r.matches.map((row) => renderKnowledgeCard(row, "result-card")));
    } catch (error) { empty(results, error.message); showToast(error.message, true); }
    finally { button.disabled = false; }
  });
  qsa(".query-examples button").forEach((b) => b.addEventListener("click", () => { const f = byId("searchForm"); f.elements.query.value = b.textContent; f.requestSubmit(); }));
  statusButtons.forEach((b) => b.addEventListener("click", () => { syncStatusToolbar(b.dataset.chunkStatus || ""); loadChunks(1); }));
  on("statusFilter", "change", () => { syncStatusToolbar(byId("statusFilter").value); loadChunks(1); });
  on("chunkKeyword", "input", renderChunks);
  on("pageSize", "change", () => loadChunks(1));
  on("prevPage", "click", () => loadChunks(chunkPage - 1));
  on("nextPage", "click", () => loadChunks(chunkPage + 1));
  on("refreshChunks", "click", () => loadChunks());
  on("refreshMaterials", "click", loadMaterials);

  loadMaterials();
  loadOverview();
  loadMiningStats();
  loadChunks();
})();

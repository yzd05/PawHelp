"use strict";
(() => {
  const { byId, qs, qsa, on, el, btn, api, busy, number, fmtTime, progressTrack, syncPressed, setText, setTexts, wireRovingToolbar } =
    window.PawHelpOperations;
  let offset = 0;
  let selected = null;
  let reviewStatus = "待审";
  let listVersion = 0;
  let detailVersion = 0;
  let submitting = false;

  const sourceNames = { retrieval_low_conf: "未命中高置信度依据", self_check: "现有知识不足以完整解答", user_feedback: "买家反馈未解决" };
  const reviewStatusLabels = { 待审: "待审核", 通过: "已采纳", 驳回: "已忽略", 全部: "全部状态" };
  const publicationLabels = { 已同步: "已发布入库", 待同步: "待同步索引", 未发布: "未发布" };

  function processingStatus(r) {
    const summary = `本次归并 ${r.processed} 条提问：新增待审工单 ${r.created ?? 0} 张，合并至已有工单 ${r.merged ?? 0} 条；异常 ${r.failed} 条，队列变更延后 ${r.deferred} 条。`;
    if (!r.failed) return summary;
    return [summary, "异常提问仍保留在待归并池中，请核实原因后再手动重试。", ...(r.errors || []).map((e) => `记录 #${e.pool_id}：${e.message}`)].join("\n");
  }

  function originalEvidence(row) {
    if (!row.originals.length) return el("div.originals", el("p.muted", "暂无关联的买家原始提问记录。"));
    return el("div.originals", row.originals.map((orig) => {
      const chunks = orig.retrieved_chunks;
      const chunkNodes =
        chunks == null
          ? [el("p.snapshot-empty", "该轮对话未保存检索快照，请结合当前知识库内容直接核实。")]
          : !chunks.length
            ? [el("p.snapshot-empty", "当轮检索未召回任何知识块，请核实是否属于尚未覆盖的服务政策或新品信息。")]
            : chunks.map((c) => el("div.evidence-chunk",
                el("h4", c.title || c.question || c.section_path || `知识块 #${c.chunk_id ?? "未知"}`),
                el("pre", c.answer ?? "未保存原文"),
                el("div.score-row", el("span", `相关度 ${number(c.score)}`), progressTrack(c.score, "score-track", "score-fill"), el("span.muted", c.section_path || "未标章节"))));
      return el("div.original-card",
        el("div.original-meta",
          el("span.source-tag", sourceNames[orig.source] || "转审记录"),
          el("time", fmtTime(orig.created_at, "未记录时间", { hour12: false })),
          el("span", `记录 #${orig.id}`)),
        el("p.raw-question", orig.raw_question),
        orig.reason ? el("p.reason-line", `触发转审说明：${orig.reason}`) : null,
        chunkNodes);
    }));
  }

  async function finishPublication(rowId, result) {
    byId("list").querySelector(`[data-review-id="${rowId}"]`)?.remove();
    const outcome = result.publication_status === "已同步"
      ? "标准答案已采纳并发布至在线知识库。"
      : result.publication_error || "标准答案已核准，索引待同步；可在“已采纳”列表重试同步。";
    setText("status", outcome);
    try {
      await loadReviews();
      setText("status", outcome);
    } catch (error) {
      setText("status", `${outcome}\n刷新列表失败：${error.message}`);
    }
  }

  async function publishFromCard(rowId, answerText, statusNode, buttons) {
    const trimmed = answerText.trim();
    if (!trimmed) { statusNode.textContent = "请先填写核实后的标准答案"; return; }
    statusNode.textContent = "";
    buttons.forEach((b) => { b.disabled = true; });
    try {
      await finishPublication(rowId, await api(`/api/review/${rowId}/approve`, "POST", { approved_answer: trimmed }));
    } catch (error) {
      statusNode.textContent = error.message;
    } finally {
      buttons.forEach((b) => { b.disabled = false; });
    }
  }

  function reviewCard(row) {
    const tone = row.review_status === "通过" ? "approved" : row.review_status === "驳回" ? "rejected" : "";
    const titleRow = el("div.review-title-row",
      el("h3", row.normalized_question),
      el("span.status-tag", { cls: tone }, reviewStatusLabels[row.review_status] || row.review_status),
      row.review_status === "通过"
        ? el("span.publication-tag", { cls: row.publication_status === "已同步" ? "" : "pending" }, publicationLabels[row.publication_status] || row.publication_status)
        : null);
    const badge = el("span.frequency-badge", { cls: row.occurrence_count >= 3 ? "hot" : "" }, `提问 ${row.occurrence_count} 次`);
    const body = el("div.review-copy", titleRow);
    const actions = el("div.review-actions");
    let editorBox = null;

    if (row.review_status === "待审") {
      body.append(el("p.trigger-hint", "触发转审：客服对话未命中高置信度依据或买家反馈未解决，请核实下方标准答案后发布。"));
      const inspectBtn = btn("核对原问弹窗", () => busy(inspectBtn, () => detail(row.id)));
      actions.append(inspectBtn);
      const editorId = `inline-answer-${row.id}`;
      const textarea = el("textarea", { id: editorId, maxLength: 10000, placeholder: "填写经核实的标准客服答案，采纳后将写入知识库…", value: row.ai_suggested_answer || "" });
      const inlineStatus = el("p.inline-editor-status", { role: "status" }, "");
      const approveBtn = btn("采纳并发布到知识库", () => publishFromCard(row.id, textarea.value, inlineStatus, [approveBtn, rejectBtn, inspectBtn]), { cls: "approve", dataset: { action: "approve" } });
      const rejectBtn = btn("忽略", () => busy(rejectBtn, async () => {
        await api(`/api/review/${row.id}/reject`, "POST");
        await loadReviews();
        setText("status", "已忽略该工单，不写入知识库；同类问法后续仅累计频次。");
      }), { cls: "danger", dataset: { action: "reject" } });
      editorBox = el("div.inline-editor-block",
        el("label", { for: editorId }, "标准答案修订", textarea),
        el("div.inline-card-footer", inlineStatus, el("div.review-actions", approveBtn, rejectBtn)));
    } else {
      body.append(el("p.answer-preview", row.approved_answer || row.ai_suggested_answer || "未填写答案内容。"));
      if (row.review_status === "通过") {
        const viewBtn = btn(row.publication_status === "已同步" ? "查看发布内容" : "查看 / 重试同步", () => busy(viewBtn, () => detail(row.id)));
        actions.append(viewBtn);
      }
    }

    let loaded = false;
    let loading = false;
    const expanded = el("details.inline-evidence", {
      ontoggle: async () => {
        if (!expanded.open || loaded || loading) return;
        loading = true;
        expanded.querySelector(".evidence-slot")?.remove();
        const slot = el("div.evidence-slot", "正在读取买家原话与检索快照…");
        expanded.append(slot);
        try {
          const fresh = await api(`/api/review/${row.id}`);
          if (!expanded.isConnected) return;
          slot.replaceChildren(originalEvidence(fresh));
          loaded = true;
        } catch (error) {
          slot.textContent = `加载失败：${error.message}。收起后重新展开可重试。`;
        } finally {
          loading = false;
        }
      },
    }, el("summary", `查看买家原问、触发原因与检索快照 · 累计 ${row.occurrence_count} 次提问`));

    return el("article.review-card", { dataset: { reviewId: row.id } },
      el("div.review-row", badge, body, actions), editorBox, expanded);
  }

  async function loadReviews() {
    const version = ++listVersion;
    const currentOffset = offset;
    let result;
    try {
      result = await api(`/api/review?status=${encodeURIComponent(reviewStatus)}&offset=${currentOffset}&sort=${byId("sort").value}`);
    } catch (error) {
      if (version !== listVersion) return;
      if (String(error.message || "").includes("隐藏访客提问明细")) {
        setTexts({ count: "公开演示环境 · 待审提问隐私保护中", page: "需访问凭证", status: "已启用访客提问隐私保护（输入访问凭证后可解锁审核队列）。" });
        byId("prev").disabled = byId("next").disabled = true;
        byId("list").replaceChildren(el("p.empty-list", "为保护在线体验访客的对话隐私，公开演示模式默认隐藏真实待审提问原文。项目维护人员可点击左下角「设置访问凭证」输入管理员密钥后查看与审核。"));
        return;
      }
      throw error;
    }
    if (version !== listVersion) return;
    byId("list").replaceChildren(...result.items.map(reviewCard));
    if (!result.items.length) byId("list").append(el("p.empty-list", "当前筛选下暂无审核工单；如有新收集的买家提问，可点击上方“归并新提问”生成候选。"));
    setTexts({
      count: `待归并买家原问：${result.unprocessed} 条 · 当前显示 ${result.items.length} 张工单 · ${reviewStatusLabels[reviewStatus] || reviewStatus}`,
      page: `第 ${currentOffset / 50 + 1} 页`,
      status: "工单队列已同步。",
    });
    byId("prev").disabled = currentOffset === 0;
    byId("next").disabled = result.items.length < 50;
  }

  async function detail(id) {
    const version = ++detailVersion;
    const row = await api(`/api/review/${id}`);
    if (version !== detailVersion || submitting) return;
    selected = id;
    setTexts({
      question: row.normalized_question,
      detailMeta: `累计提问 ${row.occurrence_count} 次 · ${reviewStatusLabels[row.review_status] || row.review_status} · ${publicationLabels[row.publication_status] || row.publication_status}${row.published_chunk_id ? ` · 对应知识块 #${row.published_chunk_id}` : ""}`,
      detailStatus: row.publication_error || "",
    });
    byId("approved").value = row.approved_answer ?? row.ai_suggested_answer ?? "";
    byId("approved").readOnly = row.review_status !== "待审";
    byId("originals").replaceChildren(originalEvidence(row));
    byId("approve").hidden = row.review_status !== "待审";
    byId("publish").hidden = row.review_status !== "通过" || row.publication_status === "已同步";
    if (!byId("detail").open) byId("detail").showModal();
  }

  async function submitReview(action) {
    if (submitting || selected == null) return;
    const answer = byId("approved").value;
    if (action === "approve" && !answer.trim()) { setText("detailStatus", "请填写核实后的标准答案"); return; }
    const id = selected;
    const controls = ["approve", "publish", "close"].map(byId);
    submitting = true;
    controls.forEach((b) => { b.disabled = true; });
    try {
      const result = await api(`/api/review/${id}/${action}`, "POST", action === "approve" ? { approved_answer: answer } : undefined);
      byId("detail").close();
      ++detailVersion;
      await finishPublication(id, result);
    } catch (error) {
      setText("detailStatus", error.message);
    } finally {
      submitting = false;
      controls.forEach((b) => { b.disabled = false; });
    }
  }

  wireRovingToolbar(qs(".status-toolbar"));
  const reload = () => busy(byId("load"), loadReviews);
  on("load", "click", reload);
  if (byId("list")) {
    const tabs = qsa("[data-status]");
    tabs.forEach((button) => button.addEventListener("click", () => {
      reviewStatus = button.dataset.status;
      offset = 0;
      syncPressed(tabs, (t) => t === button);
      reload();
    }));
    on("sort", "change", () => { offset = 0; reload(); });
    on("prev", "click", () => { offset = Math.max(0, offset - 50); reload(); });
    on("next", "click", () => { offset += 50; reload(); });
    on("process", "click", () => {
      if (!confirm("将调用上游语言模型对本批未归并提问进行标准化查重，是否继续？")) return;
      busy(byId("process"), async () => {
        const result = await api("/api/review/process", "POST");
        await loadReviews();
        setText("status", processingStatus(result));
      });
    });
    on("close", "click", () => { if (!submitting) { ++detailVersion; byId("detail").close(); } });
    on("detail", "cancel", (e) => { if (submitting) e.preventDefault(); else ++detailVersion; });
    on("approve", "click", () => submitReview("approve"));
    on("publish", "click", () => submitReview("publish"));
  }
  reload();
})();

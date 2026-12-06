"use strict";
(() => {
  const { byId, qsa, on, el, btn, progressTrack, syncPressed, setText, adminHeaders, readError } = window.PawHelpOperations;
  const STRATEGIES = ["dense", "bm25", "hybrid", "hybrid_rerank"];
  const STRATEGY_LABELS = { dense: "纯向量", bm25: "纯 BM25", hybrid: "混合 RRF", hybrid_rerank: "混合 + Rerank" };
  const STRATEGY_SWATCHES = { dense: "swatch-dense", bm25: "swatch-bm25", hybrid: "swatch-hybrid", hybrid_rerank: "swatch-rerank" };
  const BUCKETS = [
    ["A_policy", "售后与退换政策"], ["B_model", "商品型号与规格"], ["C_colloquial", "口语化提问"],
    ["E_multi", "多要点组合"], ["F_identifier", "故障码与配件号"], ["overall", "全部可答题"],
  ];
  const ANSWERABLE_BUCKETS = BUCKETS.filter(([b]) => b !== "overall");
  const QUERY_TYPE_LABELS = Object.fromEntries([...BUCKETS, ["D_absent", "超纲拒答题"]]);
  const DIFFICULTY_LABELS = { easy: "基础", medium: "中等", hard: "困难" };
  const METRIC_NAMES = { mrr: "MRR", recall_at_k: "Recall@5", evidence_coverage: "要点命中率", answer_coverage: "要点覆盖率", faithfulness: "事实有据率" };
  const RETRIEVAL_HELP = {
    mrr: "标准相关知识块的平均倒数排名，命中位置越靠前得分越高（满分 1.00）。",
    recall_at_k: "前 5 条召回知识块对标准相关依据组的覆盖率，越高越不易漏召回。",
    evidence_coverage: "前 10 条召回知识块原文对标准答案核心要点的包含率，用于定位检索侧缺失。",
  };
  const GENERATION_HELP = {
    answer_coverage: "裁判模型逐项核对最终回答对标准答案要点的覆盖比例，仅统计成功生成的可答题。",
    faithfulness: "裁判模型核查混合 + Rerank 最终回答的事实陈述是否均有当轮召回知识块支撑（合规拒答记 1.00）。",
  };
  const ISSUE_FILTERS = [["all", "全部"], ["hallucination", "事实无依据"], ["evidence", "检索要点缺失"], ["completeness", "回答要点遗漏"], ["refusal", "拒答边界偏差"]];
  const ISSUE_CHIPS = { hallucination: "疑似编造", evidence: "检索要点缺失", completeness: "回答要点遗漏", refusal: "拒答偏差" };
  const ISSUE_PAGE_SIZE = 10;

  const rerunButtons = [byId("rerunButton"), ...qsa(".rerun-trigger")];
  let report = null;
  let counts = null;
  let selectedMetric = "mrr";
  let selectedGenerationMetric = "answer_coverage";
  let selectedIssueFilter = "all";
  let selectedIssuePage = 1;
  let faithReviews = new Map();
  let reviewLoadError = "正在读取人工复核记录…";

  const percent = (v) => (v == null ? "未评测" : `${Math.round(Number(v) * 100)}%`);
  const scoredMetric = (s, b, m) => {
    const vals = b === "overall" ? report.strategies?.[s] : report.by_query_type?.[`${s}:${b}`];
    return vals?.[m] == null ? null : Number(vals[m]);
  };
  const setStatus = (msg, error = false, baseline = false) => {
    const box = byId("status");
    box.textContent = msg;
    box.className = `notice${error ? " error" : baseline ? " baseline" : ""}`;
  };
  const reportGeneratedStrategies = () => {
    const rec = report.run?.generation_strategies;
    return new Set(rec === "all" ? STRATEGIES : Array.isArray(rec) ? rec : []);
  };
  const hasSemanticCoverage = () => (report.cases || []).some((r) => Object.prototype.hasOwnProperty.call(r, "answer_coverage"));
  const setButtons = (list, disabled, label) => list.forEach((b) => { b.disabled = disabled; if (label) b.textContent = label; });

  function caseCounts() {
    if (counts) return counts;
    const bucketOf = new Map();
    const ans = new Set();
    const ref = new Set();
    for (const r of report?.cases || []) {
      bucketOf.set(r.case_id, r.query_type);
      (r.expected_answerable === false ? ref : ans).add(r.case_id);
    }
    const byBucket = {};
    for (const b of bucketOf.values()) byBucket[b] = (byBucket[b] || 0) + 1;
    const ds = report?.dataset || {};
    const answerable = ds.answerable_cases ?? ans.size;
    const refusal = ds.refusal_cases ?? ref.size;
    byBucket.overall = answerable;
    return (counts = { byBucket, answerable, refusal, total: ds.total_cases ?? answerable + refusal });
  }

  const buildLegendNodes = () => STRATEGIES.map((s) =>
    el("span", { cls: s === "hybrid_rerank" ? "is-primary" : "" }, el("i", { cls: STRATEGY_SWATCHES[s], "aria-hidden": "true" }), STRATEGY_LABELS[s]));

  const buildChartCanvas = (metricKey) => el("div.chart-canvas",
    el("div.chart-grid", { "aria-hidden": "true" }, ["1.00", "0.75", "0.50", "0.25", "0.00"].map((t) =>
      el("div.chart-grid-line", { cls: t === "0.00" ? "is-zero" : "" }, el("span", t)))),
    el("div.bucket-groups", BUCKETS.map(([b, label]) => {
      const total = caseCounts().byBucket[b];
      return el("div.bucket-group", { cls: b === "overall" ? "is-overall" : "" },
        el("div.bucket-bars", STRATEGIES.map((s) => {
          const v = scoredMetric(s, b, metricKey);
          return el("div.bucket-bar", {
            style: { height: `${Math.max(1.5, (v ?? 0) * 100)}%` },
            title: `${STRATEGY_LABELS[s]} · ${label} · ${METRIC_NAMES[metricKey]}：${v == null ? "未评测" : v.toFixed(3)}`,
          }, el("b", v == null ? "—" : v.toFixed(2)));
        })),
        el("div.bucket-label", label, total != null ? el("small", `${total} 题`) : null));
    })));

  function renderMeta() {
    const dataset = report.dataset || {};
    const run = report.run || {};
    const cases = report.cases || [];
    const judged = cases.filter((r) => r.strategy === "hybrid_rerank" && (r.faithfulness_status === "completed" || (r.faithfulness_status == null && r.faithful != null)));
    const suspected = judged.filter((r) => r.faithful === false).length;
    const stepErrors = Number(run.generation_failed ?? 0) + Number(run.coverage_failed ?? 0) + Number(run.faithfulness_failed ?? 0);
    const failedSteps = run.generation_failed == null ? "旧报告未记录"
      : run.generation_enabled === false ? "仅运行检索评估"
        : stepErrors === 0 ? "0 题报错（全流程正常）"
          : `生成回答：${run.generation_failed} 题\n要点核对：${run.coverage_failed ?? 0} 题\n事实核查：${run.faithfulness_failed ?? 0} 题`;
    const savedIssues = run.ledger_failed == null ? "旧报告未记录"
      : run.generation_enabled === false || !judged.length ? "本轮未运行事实核查"
        : Number(run.ledger_failed) > 0 ? `检出 ${suspected} 题 · 写入异常 ${run.ledger_failed} 题` : `检出 ${suspected} 题（支持人工复核）`;
    byId("runMeta").replaceChildren(...[
      ["评测题集", `${dataset.total_cases || new Set(cases.map((r) => r.case_id)).size} 题`, `${caseCounts().answerable} 道可答题 · ${caseCounts().refusal} 道超纲题`],
      ["策略结果", `${cases.length.toLocaleString("zh-CN")} 条`, "4 条检索策略同题对照"],
      ["评测语料范围", `${run.knowledge_chunks ?? "—"} 个知识块`, run.corpus_sources?.length ? `${run.corpus_sources.length} 篇知识文档同步切分` : undefined],
      ["向量 / 重排模型", `${run.embedding_model || "未记录"} · ${run.reranker_model || "未记录"}`],
      ["裁判模型", run.judge_model || (run.generation_enabled === false ? "未运行" : "未记录")],
      ["评估步骤报错", failedSteps, "统计执行异常题数，非答错题数"],
      ["疑似编造回答", savedIssues, "仅登记待复核的事实争议样本"],
      ["报告生成时间", run.generated_at ? new Date(run.generated_at).toLocaleString("zh-CN") : "历史报告"],
    ].map(([l, v, h]) => el("article.run-card", el("span", l), el("strong", v), h ? el("small", h) : null)));
  }

  function renderBucketChart() {
    setText("retrievalMetricHelp", RETRIEVAL_HELP[selectedMetric]);
    byId("bucketChart").replaceChildren(buildChartCanvas(selectedMetric));
    const ranked = STRATEGIES.filter((s) => scoredMetric(s, "overall", selectedMetric) != null)
      .sort((a, b) => scoredMetric(b, "overall", selectedMetric) - scoredMetric(a, "overall", selectedMetric));
    const reading = byId("retrievalReading");
    if (ranked.length) {
      const w = ranked[0];
      reading.replaceChildren(el("span.winner-tag", "最优策略"),
        ` ${STRATEGY_LABELS[w]} · 总体 ${METRIC_NAMES[selectedMetric]} ${scoredMetric(w, "overall", selectedMetric).toFixed(3)}（共 ${caseCounts().answerable} 道可答题）`);
    } else reading.textContent = "本轮未记录该指标；空值不计 0 分。";
    syncPressed(qsa("#metricTabs [data-metric]"), (b) => b.dataset.metric === selectedMetric, true);
  }

  function renderGenerationQuality() {
    const genEnabled = report.run?.generation_enabled !== false;
    const generated = reportGeneratedStrategies();
    const showComp = genEnabled && STRATEGIES.every((s) => generated.has(s)) && hasSemanticCoverage() && selectedGenerationMetric === "answer_coverage";
    byId("generationChart").hidden = !showComp;
    byId("productionBreakdown").hidden = !genEnabled || showComp;
    setText("generationMetricHelp", GENERATION_HELP[selectedGenerationMetric]);
    const legend = byId("generationLegend");
    if (showComp) legend.replaceChildren(...buildLegendNodes());
    else {
      const v = scoredMetric("hybrid_rerank", "overall", selectedGenerationMetric);
      legend.textContent = !genEnabled ? "本轮仅运行检索评估，未生成回答。"
        : selectedGenerationMetric === "faithfulness" ? `评估范围：混合 + Rerank 线上路线 · 总体事实有据率 ${v == null ? "—" : v.toFixed(3)}`
          : hasSemanticCoverage() ? `评估范围：混合 + Rerank 线上路线 · 总体要点覆盖率 ${v == null ? "—" : v.toFixed(3)}` : "旧口径报告未包含要点覆盖率，缺失项不计 0 分。";
    }
    if (!genEnabled) { byId("generationChart").replaceChildren(); byId("faithBars").replaceChildren(); }
    else {
      if (showComp) byId("generationChart").replaceChildren(buildChartCanvas("answer_coverage"));
      setText("productionBreakdownTitle", `混合 + Rerank · 各题型${METRIC_NAMES[selectedGenerationMetric]}`);
      byId("faithBars").replaceChildren(...BUCKETS.map(([b, label]) => {
        const v = scoredMetric("hybrid_rerank", b, selectedGenerationMetric);
        return el("div.faith-row", { cls: b === "overall" ? "is-overall" : "" },
          el("span", `${label}（${caseCounts().byBucket[b] || 0} 题）`),
          progressTrack(v ?? 0, "faith-track", selectedGenerationMetric === "answer_coverage" ? "answer-coverage" : "", { tag: "div", fillTag: "i" }),
          el("span", v == null ? "—" : v.toFixed(3)));
      }));
    }
    syncPressed(qsa("[data-generation-metric]"), (b) => b.dataset.generationMetric === selectedGenerationMetric, true);
  }

  function issueKinds(row) {
    const gen = report.run?.generation_enabled !== false;
    const kinds = [];
    if (row.faithful === false) kinds.push("hallucination");
    if (row.expected_answerable !== false && Number(row.evidence_coverage ?? 1) < 1) kinds.push("evidence");
    const cov = row.coverage_status == null ? row.answer_completeness : row.answer_coverage;
    if (gen && row.generation_status !== "failed" && row.answer && row.expected_answerable !== false && !row.refused && Number(cov ?? 1) < 1) kinds.push("completeness");
    if (gen && row.refused != null && ((row.expected_answerable !== false && row.refused) || (row.expected_answerable === false && !row.refused))) kinds.push("refusal");
    return kinds;
  }

  function faithReviewBox(row) {
    const rev = faithReviews.get(row.case_id);
    if (!rev?.available) return el("div.review-box", el("p", `人工复核：暂不可提交。${rev?.message || reviewLoadError}`));
    const statuses = ["已解决", "无需解决", ...(rev.status === "未解决" ? [] : ["未解决"])];
    return el("div.review-box",
      el("p", `人工复核状态：${rev.status}（独立存档，不改动模型评估分数）`),
      el("p", "已解决：问题已实际修复；无需解决：人工确认属于裁判误判或不影响回答。请在理由中说明依据。"),
      rev.resolution ? el("p", `上次处置理由：${rev.resolution}`) : null,
      el("form.review-form", { dataset: { reviewCase: row.case_id } },
        el("label", "处置理由（已解决／无需解决必填，最多 300 字）", el("textarea.review-reason", { name: "resolution", maxLength: 300, value: rev.resolution || "" })),
        el("div.review-buttons", statuses.map((s) => el("button.mini-button", { type: "submit", dataset: { reviewStatus: s } }, s === "未解决" ? "退回未解决" : s))),
        el("p.review-feedback")));
  }

  function renderIssues(expandedCaseId = null) {
    const all = (report.cases || []).filter((r) => r.strategy === "hybrid_rerank" && issueKinds(r).length);
    byId("issueFilters").replaceChildren(...ISSUE_FILTERS.map(([key, label]) => {
      const cnt = key === "all" ? all.length : all.filter((r) => issueKinds(r).includes(key)).length;
      const active = selectedIssueFilter === key;
      return btn(`${label} ${cnt}`, null, { cls: `issue-filter${active ? " active" : ""}`, dataset: { issueFilter: key }, "aria-pressed": String(active) });
    }));
    const issues = selectedIssueFilter === "all" ? all : all.filter((r) => issueKinds(r).includes(selectedIssueFilter));
    const totalPages = Math.max(1, Math.ceil(issues.length / ISSUE_PAGE_SIZE));
    selectedIssuePage = Math.min(Math.max(selectedIssuePage, 1), totalPages);
    const start = (selectedIssuePage - 1) * ISSUE_PAGE_SIZE;
    setText("issueCount", `当前 ${issues.length} 题 / 共 ${all.length} 题`);
    const flagged = all.filter((r) => r.faithful === false);
    const reviewed = flagged.map((r) => faithReviews.get(r.case_id)).filter((s) => s?.available);
    const byStatus = (s) => reviewed.filter((st) => st.status === s).length;
    setText("reviewNotice", reviewLoadError ||
      `共 ${flagged.length} 道事实争议题支持人工处置：未解决 ${byStatus("未解决")}、已解决 ${byStatus("已解决")}、无需解决 ${byStatus("无需解决")}${reviewed.length < flagged.length ? `；另有 ${flagged.length - reviewed.length} 道记录与当前快照未对齐，暂不可提交` : ""}。`);
    const list = byId("issueList");
    if (!issues.length) { list.replaceChildren(el("div.empty", "当前筛选条件下暂无待排查样本。")); return byId("issuePagination").replaceChildren(); }
    list.replaceChildren(...issues.slice(start, start + ISSUE_PAGE_SIZE).map((r) =>
      el("details.issue", { open: r.case_id === expandedCaseId },
        el("summary", el("span.issue-title", `${r.case_id} · ${r.query}`), issueKinds(r).map((k) => el("span.chip", { cls: k === "hallucination" ? "bad" : "" }, ISSUE_CHIPS[k]))),
        el("div.issue-body",
          el("p", `${METRIC_NAMES.evidence_coverage}：${percent(r.evidence_coverage)} · ${METRIC_NAMES.answer_coverage}：${percent(r.answer_coverage)} · ${METRIC_NAMES.faithfulness}：${percent(r.faithfulness)}`),
          el("p", `事实核查说明：${r.faithfulness_reason || "本题未返回核查说明"}`),
          el("div.answer", r.answer || (r.refused ? "本题已触发拒答" : "未生成回答")),
          el("p", `召回链路：共 ${(r.citations || []).length} 个知识块 · 标准相关知识块：${(r.relevant_chunk_ids || []).join(", ") || "无（超纲拒答题）"}`),
          r.faithful === false ? faithReviewBox(r) : null,
          el("div.issue-actions", btn("查看四路证据", null, { cls: "mini-button", dataset: { inspectCase: r.case_id } }))))));
    byId("issuePagination").replaceChildren(
      el("span.page-status", `第 ${selectedIssuePage} / ${totalPages} 页 · ${start + 1}-${Math.min(start + ISSUE_PAGE_SIZE, issues.length)} / ${issues.length} 条`),
      el("div.page-buttons",
        btn("上一页", null, { cls: "page-button", dataset: { issuePage: selectedIssuePage - 1 }, disabled: selectedIssuePage === 1 }),
        Array.from({ length: totalPages }, (_, i) => {
          const p = i + 1;
          return btn(String(p), null, { cls: `page-button${p === selectedIssuePage ? " active" : ""}`, dataset: { issuePage: p }, "aria-label": `第 ${p} 页`, "aria-current": p === selectedIssuePage ? "page" : "false" });
        }),
        btn("下一页", null, { cls: "page-button", dataset: { issuePage: selectedIssuePage + 1 }, disabled: selectedIssuePage === totalPages })));
  }

  function renderFullTable() {
    const bestMrr = Math.max(...STRATEGIES.map((s) => Number(report.strategies?.[s]?.mrr || 0)));
    const generated = reportGeneratedStrategies();
    const cell = (v, blank = false, asPct = false) =>
      el("td.table-number", blank || v == null ? "—" : asPct ? `${(Number(v) * 100).toFixed(2)}%` : Number(v).toFixed(3));
    byId("summaryTable").replaceChildren(...STRATEGIES.map((s) => {
      const v = report.strategies?.[s] || {};
      const gen = generated.has(s);
      return el("tr", { cls: Number(v.mrr || 0) === bestMrr ? "best-row" : "" },
        el("th", { scope: "row" }, STRATEGY_LABELS[s]),
        ...ANSWERABLE_BUCKETS.map(([b]) => cell(scoredMetric(s, b, "mrr"))),
        cell(v.mrr), cell(v.recall_at_k), cell(v.evidence_coverage),
        cell(v.answer_coverage, !gen), cell(v.faithfulness, !gen || s !== "hybrid_rerank"),
        cell(v.refusal_accuracy, !gen, true), cell(v.false_refusal_rate, !gen, true));
    }));
    const lowest = ANSWERABLE_BUCKETS.map(([b, l]) => [l, scoredMetric("hybrid_rerank", b, "mrr")]).filter(([, v]) => v != null).sort((a, b) => a[1] - b[1])[0];
    setText("tableReading",
      `浅绿高亮行标记总体 MRR 最优路线。${lowest ? `混合 + Rerank 当前最低分桶为「${lowest[0]}」（MRR ${lowest[1].toFixed(3)}）。` : ""}超纲正确拒答率分母为 ${caseCounts().refusal} 道库外题，库内误拒率分母为 ${caseCounts().answerable} 道可答题。`);
  }

  function renderSummary() {
    const prod = report.strategies?.hybrid_rerank || {};
    const [bestStrategy, bestMrr] = STRATEGIES.filter((s) => report.strategies?.[s])
      .map((s) => [s, Number(report.strategies[s].mrr || 0)]).sort((a, b) => b[1] - a[1])[0] || ["hybrid_rerank", 0];
    const gen = report.run?.generation_enabled !== false;
    const prodCases = (report.cases || []).filter((r) => r.strategy === "hybrid_rerank" && r.refused != null);
    const ans = prodCases.filter((r) => r.expected_answerable !== false);
    const ref = prodCases.filter((r) => r.expected_answerable === false);
    const falseRate = prod.false_refusal_rate == null ? "未评测" : `${(Number(prod.false_refusal_rate) * 100).toFixed(2)}%`;
    byId("metrics").replaceChildren(...[
      [`最佳整体 MRR · ${STRATEGY_LABELS[bestStrategy]}`, bestMrr.toFixed(3), "四路策略中标准相关知识块综合排序最高。"],
      ["库内误拒率", gen ? falseRate : "未运行", ans.length ? `${ans.filter((r) => r.refused).length}/${ans.length} 道可答题触发保守拒答，越低越好。` : "库内可答题被误判拒答的比例，越低越好。"],
      ["超纲正确拒答率", gen ? percent(prod.refusal_accuracy) : "未运行", ref.length ? `${ref.filter((r) => r.refused).length}/${ref.length} 道超纲无依据题准确拒答，越高越好。` : "超出知识库范围的问题准确拒答比例，越高越好。"],
    ].map(([n, v, h]) => el("article.metric", el("span.metric-name", n), el("strong.metric-value", v), el("small.metric-hint", h))));
    byId("strategyLegend").replaceChildren(...buildLegendNodes());
    renderBucketChart();
    renderGenerationQuality();
    renderIssues();
    renderFullTable();
  }

  function groupedCases() {
    const groups = new Map();
    for (const item of report.cases || []) {
      if (!groups.has(item.case_id)) groups.set(item.case_id, []);
      groups.get(item.case_id).push(item);
    }
    return groups;
  }

  function renderCase(caseId) {
    const rows = groupedCases().get(caseId) || [];
    const grid = byId("strategyGrid");
    if (!rows.length) return grid.replaceChildren(el("div.empty", "暂无该题的评估结果"));
    const base = rows.find((i) => i.query) || rows[0];
    const relIds = base.relevant_chunk_ids || [];
    byId("caseSummary").replaceChildren(
      el("h3", `${base.case_id} · ${base.query || ""}`),
      el("div.case-meta",
        el("span.chip", `题型：${QUERY_TYPE_LABELS[base.query_type] || base.query_type || "未分类"}`),
        el("span.chip", `难度：${DIFFICULTY_LABELS[base.difficulty] || base.difficulty || "常规"}`),
        el("span.chip", `标准相关知识块 ${relIds.length} 块：${relIds.join(", ") || "无（超纲拒答题）"}`)));
    const byStrat = Object.fromEntries(rows.map((r) => [r.strategy, r]));
    grid.replaceChildren(...STRATEGIES.map((s) => {
      const r = byStrat[s];
      if (!r) return el("article.strategy-card", el("h3", STRATEGY_LABELS[s]), el("div.card-body", el("div.empty", "无数据")));
      const gen = Boolean(r.answer);
      const ansCov = !gen ? "未运行" : hasSemanticCoverage() ? percent(r.answer_coverage) : "旧报告未评测";
      const checked = r.faithfulness_status === "completed" || (r.faithfulness_status == null && r.faithful != null && gen);
      const relevant = new Set(r.relevant_chunk_ids || []);
      const citations = (r.citations || []).map((src) => {
        const hit = relevant.has(src.chunk_id);
        return el("li.evidence", { cls: hit ? "hit" : "" },
          el("span.evidence-rank", `#${src.n} · 知识块 #${src.chunk_id}${hit ? " · 命中标准依据" : ""}`),
          el("strong.evidence-title", src.question || "未标问题"),
          el("span.evidence-path", src.section_path || "未标章节"),
          el("p.evidence-answer", el("strong", "知识块回答"), String(src.answer || "").trim() || "该知识块无正文内容"));
      });
      return el("article.strategy-card", el("h3", STRATEGY_LABELS[s]), el("div.card-body",
        el("div.coverage", [
          `Recall@5：${percent(r.recall_at_k)}`,
          `倒数排名 (RR)：${r.reciprocal_rank == null ? "未评测" : Number(r.reciprocal_rank).toFixed(3)}`,
          `${METRIC_NAMES.evidence_coverage}：${percent(r.evidence_coverage)}`,
          `${METRIC_NAMES.answer_coverage}：${ansCov}`,
          `${METRIC_NAMES.faithfulness}：${checked ? percent(r.faithfulness) : r.faithfulness_status === "failed" ? "核查失败" : "未运行"}`,
        ].map((line) => el("span", line))),
        el("ol.ranking", citations.length ? citations : el("li.evidence", "未召回知识块")),
        el("div.answer", el("strong", r.refused ? "明确拒答\n" : "最终回答\n"),
          r.answer || (r.generation_status === "failed" ? `生成回答异常：${r.generation_error || "原因未记录"}` : "本路线未生成回答")),
        el("div.case-meta", checked
          ? `事实依据核查：${r.faithful ? "有据通过" : "疑似编造，待人工复核"} · ${r.faithfulness_reason || "未附说明"}`
          : `事实依据核查：${r.faithfulness_status === "failed" ? "核查失败" : "未运行"}`)));
    }));
  }

  function renderReport(payload) {
    report = payload;
    counts = null;
    document.body.classList.remove("report-missing");
    byId("emptyState").hidden = true;
    setText("rerunCopy", `运行 ${caseCounts().total} 道评测题 × 4 条检索路线；默认四路生成并评估要点覆盖率，取消顶部勾选可仅生成混合 + Rerank 回答以节省模型调用。`);
    faithReviews = new Map();
    reviewLoadError = "正在读取人工复核记录…";
    renderMeta();
    renderSummary();
    const groups = groupedCases();
    const picker = byId("casePicker");
    picker.replaceChildren(...Array.from(groups.entries()).map(([id, rows]) =>
      el("option", { value: id }, `${id} · ${rows.find((i) => i.query)?.query || ""}`)));
    if (picker.value) renderCase(picker.value);
    const caseCount = report.dataset?.total_cases || groups.size;
    if (report.dataset_alignment?.status === "stale") {
      setStatus(`当前评测题已修改，页面显示的是旧题目的历史分数（至少 ${report.dataset_alignment.changed_cases} 题标注已变）；请重新运行评估后再据此验收。`, true);
    } else if (report.is_baseline_snapshot) {
      setStatus(`当前展示内置基准评测快照（${caseCount} 题 · ${Object.keys(report.strategies || {}).length} 路检索对照），绿色知识块代表命中标准相关知识块。`, false, true);
    } else {
      const base = `已加载最新评测报告（${caseCount} 题 · ${report.cases?.length || 0} 条策略结果）。`;
      setStatus(hasSemanticCoverage() ? `${base}绿色知识块代表命中标准相关知识块。` : `${base}这是旧口径报告，不含答案语义覆盖度；新评估完成前请勿将缺失指标当成 0 分。`);
    }
  }

  async function requestJson(url, fallback, opts = {}) {
    const res = await fetch(url, { cache: "no-store", headers: adminHeaders(opts.body ? { "Content-Type": "application/json" } : {}), ...opts });
    if (!res.ok) throw new Error(opts.onError?.(res) || await readError(res, typeof fallback === "function" ? fallback(res.status) : fallback));
    return res.json();
  }

  async function loadReport() {
    const res = await fetch("/v1/rag-eval/report", { cache: "no-store", headers: adminHeaders() });
    if (res.status === 404) { document.body.classList.add("report-missing"); byId("emptyState").hidden = false; return setStatus("尚未生成评估报告。"); }
    if (!res.ok) throw new Error(await readError(res, `读取报告失败（${res.status}）`));
    renderReport(await res.json());
    await loadFaithReviews();
  }

  async function loadFaithReviews() {
    const src = report;
    try {
      const payload = await requestJson("/v1/rag-eval/faith-cases", (s) => `人工复核记录暂不可用（${s}）`);
      if (report !== src) return;
      faithReviews = new Map(Object.entries(payload.cases || {}));
      reviewLoadError = "";
    } catch (error) {
      if (report !== src) return;
      faithReviews = new Map();
      reviewLoadError = `${error.message || "人工复核记录暂不可用"}；报告仍可查看，暂不能提交处置。`;
    }
    renderIssues();
  }

  const delegate = (id, sel, fn) => on(id, "click", (e) => { const hit = e.target.closest(sel); if (hit && !hit.disabled) fn(hit); });
  on("casePicker", "change", (e) => renderCase(e.target.value));
  delegate("metricTabs", "[data-metric]", (b) => { selectedMetric = b.dataset.metric; renderBucketChart(); });
  delegate("generationTabs", "[data-generation-metric]", (b) => { selectedGenerationMetric = b.dataset.generationMetric; renderGenerationQuality(); });
  delegate("issueFilters", "[data-issue-filter]", (b) => { selectedIssueFilter = b.dataset.issueFilter; selectedIssuePage = 1; renderIssues(); });
  delegate("issuePagination", "[data-issue-page]", (b) => { selectedIssuePage = Number(b.dataset.issuePage); renderIssues(); byId("issueFilters").scrollIntoView({ behavior: "smooth", block: "start" }); });
  delegate("issueList", "[data-inspect-case]", (b) => { byId("casePicker").value = b.dataset.inspectCase; renderCase(b.dataset.inspectCase); byId("caseSummary").scrollIntoView({ behavior: "smooth", block: "start" }); });
  on("issueList", "submit", async (e) => {
    const form = e.target.closest("[data-review-case]");
    if (!form) return;
    e.preventDefault();
    const evalId = form.dataset.reviewCase;
    const rev = faithReviews.get(evalId);
    const status = e.submitter?.dataset.reviewStatus;
    const resolution = form.elements.resolution.value.trim();
    const feedback = form.querySelector(".review-feedback");
    if (!rev?.available || !status) return;
    if (status !== "未解决" && !resolution) { feedback.textContent = "请先填写处置理由。"; return form.elements.resolution.focus(); }
    const btns = qsa("button", form);
    setButtons(btns, true);
    feedback.textContent = "正在保存…";
    try {
      const saved = await requestJson(`/v1/rag-eval/faith-cases/${encodeURIComponent(evalId)}/status`, (s) => `保存失败（${s}），请检查后重试。`, {
        method: "POST",
        onError: (res) => (res.status === 409 ? "记录已被更新或评估已重跑，请刷新页面再复核。" : ""),
        body: JSON.stringify({ status, resolution: status === "未解决" ? null : resolution, expected_seen_count: rev.seen_count, expected_status: rev.status, expected_resolution: rev.resolution }),
      });
      faithReviews.set(evalId, saved);
      renderIssues(evalId);
    } catch (error) {
      feedback.textContent = error.message || "保存失败，请重试。";
      setButtons(btns, false);
    }
  });

  async function rerunEvaluation() {
    const fullGen = byId("fullGeneration").checked;
    const mode = fullGen ? "四条路线均执行回答生成与裁判评分，模型调用量较高" : "仅对混合 + Rerank 路线执行回答生成与裁判评分";
    const scope = report ? `${caseCounts().total} 题` : "全部评测题";
    if (!window.confirm(`将对${scope}运行四种检索策略，${mode}。确定继续吗？`)) return;
    setButtons(rerunButtons, true, "评估运行中…");
    setStatus(`正在运行${scope}评测：四路检索 + ${mode}，请保持页面打开。`, false);
    try {
      renderReport(await requestJson("/v1/rag-eval/run", (s) => `评估失败（${s}）`, {
        method: "POST", body: JSON.stringify({ confirm_external_model_usage: true, full_generation: fullGen }),
      }));
      await loadFaithReviews();
    } catch (error) { setStatus(error.message || "评估失败，请检查服务日志。", true); }
    finally { setButtons(rerunButtons, false, "重新运行评估"); }
  }

  rerunButtons.forEach((b) => b.addEventListener("click", rerunEvaluation));
  loadReport().catch((error) => setStatus(error.message || "读取报告失败", true));
})();

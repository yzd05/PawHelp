"use strict";
(() => {
  const { byId, on, el, btn, api, table, number: score, fmtPct, fmtTime, progressTrack, setText } = window.PawHelpOperations;
  const content = byId("content");
  const path = location.pathname;
  const params = new URLSearchParams(location.search);
  const subpages = [["/acceptance", "运行概览"], ["/acceptance/eval", "评估报告"], ["/acceptance/errors", "偏差复核"]];
  const sources = {
    low_confidence: "未命中高置信度依据", user_feedback: "买家反馈未解决", negative_feedback: "买家反馈未解决",
    retrieval_low_confidence: "未命中高置信度依据", retrieval_low_conf: "未命中高置信度依据",
    self_check: "现有知识不足以解答", synthetic: "扩充测试样本", real_pool: "真实咨询样本",
  };
  const reviews = { pending: "待审核", approved: "已采纳", rejected: "已忽略", published: "已发布", 待审: "待审核", 通过: "已采纳", 驳回: "已忽略" };

  const percent = (v) => fmtPct(v, 1, "—");
  const date = (v) => fmtTime(v, "—", { hour12: false });
  const body = (r, k) => (r[k]?.present ? r[k].data : null);
  const currentEval = (r) => (r.evaluation?.present && !r.evaluation.stale ? r.evaluation.data : null);
  const sourceSummary = (counts, emptyText = "未记录") => Object.entries(counts || {}).map(([k, n]) => `${sources[k] || k} ${n} 条`).join("、") || emptyText;
  const heading = (title, subtitle) => { setText("title", title); document.title = `${title} · PawHelp`; setText("subtitle", subtitle); };
  const link = (href, text, cls) => el("a", { href, cls }, text);
  const actionsRow = (...items) => el("div.topic-page-actions", ...items);
  const section = (title, note) => { const box = el("section", el("h2", title), note ? el("p.muted", note) : null); content.append(box); return box; };
  const notice = (box, text, tone = "") => box.append(el("p", { cls: `topic-notice ${tone}`.trim() }, text));
  const empty = (box, text) => box.append(el("p.empty-list", text));
  const badge = (text, tone = "") => el("span", { cls: `topic-tag ${tone}`.trim() }, text);
  const tags = (labels, classify = () => "") => el("span.topic-tags", (labels || []).map((l) => badge(l, classify(l))));
  const details = (box, title, text) => box.append(el("details.inline-note-fold", el("summary", title), el("p.muted", text)));
  const cards = (values, target = content) => target.append(el("div.topic-cards", values.map(([l, v, note]) =>
    el("article", el("div.muted", l), el("p.topic-value", v ?? "—"), note ? el("small.muted", note) : null))));
  const tabular = (box, headers, rows, regionLabel, wrapCls = "") =>
    box.append(el("div.table-wrap", { cls: wrapCls, tabIndex: 0, role: "region", "aria-label": regionLabel || box.querySelector("h2")?.textContent || "数据表格" }, table(headers, rows)));

  const pageLink = (label, page, overrides = {}) => {
    const q = new URLSearchParams({ label, page });
    if (path === "/topics/questions") {
      for (const k of ["q", "source", "review_status"]) { const v = overrides[k] ?? params.get(k); if (v && v !== "all") q.set(k, v); }
    }
    return `/topics/questions?${q}`;
  };

  function foldSection(box, title) {
    const fold = el("details.topic-technical", el("summary", title || box.querySelector("h2")?.textContent || "详细信息"));
    box.before(fold);
    fold.append(box);
    box.querySelector("h2")?.remove();
    box.classList.add("topic-fold-body");
    return fold;
  }

  const selection = (label, name, options, value, ariaLabel) =>
    el("label.topic-field", label,
      el("select", { name, value: value || "all", ...(ariaLabel ? { "aria-label": ariaLabel } : {}) }, options.map(([k, t]) => el("option", { value: k }, t))));
  const searchField = (label, props = {}) => {
    const input = el("input", { type: "search", autocorrect: "off", autocapitalize: "none", spellcheck: false, placeholder: "输入提问关键词", ...props });
    return { field: el("label.topic-field", label, input), input };
  };
  const pager = (target, page, pages, total, change) => target.append(el("nav.topic-pagination", { "aria-label": "分页" },
    btn("← 上一页", () => change(page - 1), { disabled: page <= 1 }),
    btn("下一页 →", () => change(page + 1), { disabled: page >= pages }),
    el("span.muted", `第 ${page} / ${Math.max(1, pages)} 页 · 共 ${total} 条`)));

  async function topics() {
    heading("买家咨询热点", "洞察买家高频咨询与知识盲区分布，指导知识库优先补充。");
    const report = await api("/api/topics/distribution");
    cards([
      ["已归类咨询", report.total, "已完成主题归类的买家提问"],
      ["独立诉求数", report.unique_gaps_total, "同义问法合并去重后"],
      ["命中业务主题", `${report.hit_topics} / ${report.topics.length}`, "已有咨询记录的主题类目"],
      ["待归类候选", report.pending_merged, "已完成问法归并、等待批量分类"],
    ]);
    content.append(actionsRow(el("p.muted", report.latest ? `最近归类时间：${date(report.latest)}` : "暂无历史归类记录"), link("/review", "前往知识审核 →", "topic-action primary")));

    const box = section("各业务主题咨询占比");
    const { field: searchLabel, input: search } = searchField("搜索主题", { placeholder: "输入业务主题名称" });
    const sortField = selection("排序方式", "sort", [["count", "咨询量从高到低"], ["unique_gaps", "独立诉求从高到低"]], "count");
    const sortSelect = sortField.querySelector("select");
    const toggle = el("input", { type: "checkbox" });
    const results = el("div");
    box.append(el("search", { "aria-label": "业务主题筛选" }, el("div.topic-filterbar", searchLabel, sortField, el("label.topic-checkbox", toggle, el("span", "显示暂无记录的主题")))), results);

    function render() {
      results.replaceChildren();
      const key = sortSelect.value;
      const visible = [...report.topics].filter((i) => (toggle.checked || i.count > 0) && i.label.includes(search.value.trim()))
        .sort((a, b) => b[key] - a[key] || b.count - a.count);
      if (!visible.length) empty(results, report.total ? "未找到匹配的业务主题，请调整筛选条件。" : "暂无归类记录，完成提问归并与批量分类后将展示于此。");
      const max = Math.max(1, ...report.topics.map((i) => i.count));
      const total = Math.max(1, report.total || 0);
      for (const item of visible) {
        const share = report.total > 0 ? `${item.count} 条 · ${((item.count / total) * 100).toFixed(0)}%` : `${item.count} 条`;
        results.append(el("details.topic-distribution-row", { cls: item.count ? "" : "is-zero" },
          el("summary.topic-overview-row",
            el("span.topic-name", el("strong", item.label), el("small.muted", `${item.unique_gaps} 个独立诉求`)),
            progressTrack(item.count / max, "topic-track", "topic-fill"),
            el("strong.topic-record-count", share), el("span.topic-expand-label", "原问示例")),
          el("div.topic-samples",
            !item.samples.length ? el("p.muted", "该业务主题下暂无买家提问示例。") : null,
            el("ul", item.samples.map((t) => el("li", t))),
            link(pageLink(item.label, 1), "查看买家提问明细 →", "topic-action"))));
      }
      results.append(el("p.muted", `当前展示 ${visible.length} / ${report.topics.length} 个业务主题 · 多诉求咨询分别计入各相关主题`));
    }
    search.addEventListener("input", render);
    sortSelect.addEventListener("change", render);
    toggle.addEventListener("change", render);
    render();
  }

  async function questions() {
    const label = params.get("label") || "商品信息";
    const reqPage = Number(params.get("page"));
    const page = Number.isFinite(reqPage) ? Math.max(1, Math.floor(reqPage)) : 1;
    const req = new URLSearchParams({ label, page });
    for (const k of ["q", "source", "review_status"]) if (params.get(k)) req.set(k, params.get(k));
    let report;
    let distribution;
    try {
      [report, distribution] = await Promise.all([api(`/api/topics/questions?${req}`), api("/api/topics/distribution")]);
    } catch (error) {
      if (String(error.message || "").includes("隐藏访客提问明细")) {
        heading(`${label} · 买家提问明细`, "检视已脱敏的买家真实问法、触发来源与知识审核进度。");
        section("脱敏买家提问列表").append(
          el("p.empty-list", "为保护在线体验访客的提问隐私，公开演示环境默认隐藏逐条买家提问原文（主题分布统计与分类模型评估报告仍可免密浏览）。维护人员可点击左下角「设置访问凭证」输入管理员密钥解锁。"),
          link("/topics", "← 返回咨询热点分布", "topic-action"));
        return;
      }
      throw error;
    }

    heading(`${label} · 买家提问明细`, "检视已脱敏的买家真实问法、触发来源与知识审核进度。");
    content.append(el("nav.topic-category-tabs", { "aria-label": "切换业务主题" },
      [...distribution.topics].sort((a, b) => b.count - a.count).map((item) =>
        el("a", { href: pageLink(item.label, 1), cls: item.count ? "" : "is-zero", "aria-current": item.label === label ? "page" : undefined }, `${item.label} ${item.count}`))));

    const box = section("脱敏买家提问列表");
    const { field: textLabel } = searchField("搜索提问", { name: "q", maxLength: 200, value: params.get("q") || "" });
    box.append(
      actionsRow(link("/topics", "← 返回咨询热点", "topic-action"), link("/review", "前往知识审核 →", "topic-action")),
      el("search", { "aria-label": "筛选买家提问" },
        el("form.topic-filterbar", { method: "get", action: "/topics/questions" },
          el("input", { type: "hidden", name: "label", value: label }), textLabel,
          selection("触发来源", "source", [["all", "全部来源"], ["retrieval_low_conf", "未命中高置信度依据"], ["self_check", "现有知识不足以解答"], ["user_feedback", "买家反馈未解决"]], params.get("source")),
          selection("知识审核进度", "review_status", [["all", "全部状态"], ["待审", "待审核"], ["通过", "已采纳"], ["驳回", "已忽略"], ["unmerged", "待归并"]], params.get("review_status")),
          el("button", { type: "submit" }, "筛选"),
          link(pageLink(label, 1, { q: "", source: "all", review_status: "all" }), "重置", "topic-reset"))),
      el("p.muted", `共匹配 ${report.total} 条买家提问`));

    if (!report.items.length) empty(box, report.total ? "当前页暂无记录，请返回上一页或切换其他主题。" : "该业务主题下暂无匹配的买家提问。");
    for (const item of report.items) {
      const card = el("article.topic-question", el("h3", item.text), tags(item.labels),
        el("div.topic-meta", [
          `触发来源：${sources[item.source] || item.source || "未记录"}`,
          `归并频次：${item.occurrence_count == null ? "待归并" : `累计 ${item.occurrence_count} 次提问`}`,
          `审核状态：${reviews[item.review_status] || item.review_status || "待归并"}`,
          `归类时间：${date(item.classified_at)}`,
        ].map((t) => el("span", t))));
      details(card, "查看脱敏买家原话", item.raw_text);
      if (!item.normalized) card.append(el("p.muted", "该提问尚未归并至审核工单，当前展示脱敏原话。"));
      box.append(card);
    }
    pager(box, report.page, report.pages, report.total, (next) => { location.href = pageLink(label, next); });
    details(box, "字段说明", "所有手机号、订单号与联系方式均已自动脱敏；审核状态表示知识库补充进度。");
  }

  function policyFor(report, label) {
    const p = body(report, "acceptance_policy");
    for (const [k, title] of [["strict", "核心保障"], ["standard", "常规保障"], ["observe", "长尾观察"]]) {
      if (p?.[k]?.labels?.includes(label)) return { title, minimum: p[k].minimum_f1 };
    }
    return { title: "未配置", minimum: null };
  }

  function grade(row, report) {
    const p = policyFor(report, row.label);
    if (p.minimum == null) return { text: "观察项", tone: "neutral" };
    if (!row.support) return { text: "缺少样本", tone: "warning" };
    return row.f1 >= p.minimum ? { text: `≥ ${p.minimum.toFixed(2)} 达标`, tone: "good" } : { text: `< ${p.minimum.toFixed(2)} 待优化`, tone: "bad" };
  }

  function invalidReport(box, report, key, name) {
    if (!report[key]?.present) { empty(box, `${name}尚未生成${report[key]?.error ? `：${report[key].error}` : "。"}`); return true; }
    if (report[key].stale) { notice(box, `${name}与当前模型或数据集版本不一致，暂不作为有效评估依据。${(report[key].stale_reasons || []).join("；")}`, "warning"); return true; }
    return false;
  }

  const metricBar = (v) => el("div.topic-metric", el("span", score(v)), progressTrack(v || 0, "topic-mini-track"));

  function evaluations(report) {
    heading("分类模型评估报告", "基于独立测试集评估各业务主题的识别准确率与召回率。");
    const data = currentEval(report);
    const summary = section("综合识别表现");
    if (!invalidReport(summary, report, "evaluation", "测试集评估报告")) {
      summary.append(el("div.topic-two-columns", [
        ["micro", "微平均综合表现", "汇总全部测试样本的识别结果，反映高频主流主题的整体准确度。"],
        ["macro", "宏平均均衡表现", "对全部业务主题等权取平均，反映低频长尾主题的均衡识别能力。"],
      ].map(([key, title, desc]) => el("article", el("h3", title), el("p.muted", desc),
        el("div.topic-metric-values", [["precision", "准确率"], ["recall", "召回率"], ["f1", "综合 F1"]]
          .map(([k, n]) => el("div", el("strong", score(data[key][k])), el("small", n))))))));
      cards([["测试集样本量", data.size], ["全标签完全一致率", percent(data.exact_match)], ["当前分类阈值", data.threshold], ["存在偏差样本", data.errors.wrong_samples]], summary);
      notice(summary, `测试样本构成：${sourceSummary(data.source_counts)}。建议结合下方分主题明细逐项核查长尾类目表现。`);

      const s = section("各业务主题指标与达标线", "样本数为测试集中包含该主题的标准样本量；保障等级仅用于质量核验，不改变线上推理阈值。");
      tabular(s, ["业务主题", "保障等级", "准确率", "召回率", "综合 F1", "样本数", "评估结论"],
        data.per_class.map((r) => { const g = grade(r, report); return [r.label, policyFor(report, r.label).title, metricBar(r.precision), metricBar(r.recall), metricBar(r.f1), r.support, badge(g.text, g.tone)]; }),
        "各业务主题分类评估指标表", "topic-evaluation-table");
      const policy = body(report, "acceptance_policy");
      notice(s, policy ? `达标要求：核心保障类目 F1 ≥ ${score(policy.strict.minimum_f1)}，常规保障类目 F1 ≥ ${score(policy.standard.minimum_f1)}，长尾观察类目不设硬性门槛。` : "当前未配置分主题 F1 达标线，仅展示实测指标。");

      const matrices = section("各主题分类判定统计", "每个业务主题独立执行二分类判定；单条问题发生主题错位时会同时记入一次误判归入与一次遗漏未标。");
      notice(matrices, `共完成 ${data.size * data.per_class.length} 次主题判定：误判归入 ${data.errors.false_positive_labels} 次，遗漏未标 ${data.errors.false_negative_labels} 次，涉及 ${data.errors.wrong_samples} 条测试提问。`);
      matrices.append(
        el("div.topic-matrices", data.per_class.map((r) => el("article", el("h3", r.label), el("div.topic-matrix-cells",
          [[r.matrix[0][0], "正确排除", "neutral"], [r.matrix[0][1], "误判归入", "bad"], [r.matrix[1][0], "遗漏未标", "bad"], [r.matrix[1][1], "准确命中", "good"]]
            .map(([v, t, tone]) => el("div", { cls: tone }, el("strong", v), el("small", t))))))),
        link("/acceptance/errors", "查看偏差样本复核 →", "topic-action"));
      foldSection(matrices, "各主题识别明细与混淆统计");
    }
    thresholdScan(report);
  }

  function thresholdScan(report) {
    const box = section("验证集阈值优选", "分类阈值完全在独立验证集上选定，不接触测试集样本。");
    foldSection(box, "分类阈值优选记录");
    if (!body(report, "threshold")) return empty(box, "暂无验证集阈值扫描记录。");
    const data = report.threshold.data;
    const model = body(report, "model");
    const chosen = data.chosen;
    if (!chosen || !Array.isArray(data.trials)) return empty(box, "阈值扫描记录字段不完整。");
    for (const t of data.trials) {
      box.append(el("div.topic-scan-row", { cls: t.threshold === chosen.threshold ? "selected" : "" },
        el("strong", t.threshold.toFixed(2)), progressTrack(t.micro_f1, "topic-track", "topic-fill"),
        el("span", score(t.micro_f1)), el("small.muted", `${t.threshold === chosen.threshold ? "已选用 · " : ""}误判 ${t.fp} / 漏标 ${t.fn}`)));
    }
    const matches = chosen.threshold === model?.threshold;
    notice(box, `验证集样本 ${report.threshold.validation_size ?? "未记录"} 条 · 优选阈值 ${chosen.threshold.toFixed(2)} · 当前模型配置阈值 ${model?.threshold ?? "未记录"}，${matches ? "二者配置一致" : "配置不一致，请核对模型文件"}。`, matches ? "good" : "warning");
  }

  function errors(report) {
    heading("偏差样本复核", "对比人工标准主题与模型预测结果，定位易混淆问法并指导语料补充。");
    const box = section("测试集偏差样本明细");
    if (invalidReport(box, report, "errors", "偏差样本记录")) return;
    const rows = report.errors.data;
    const missed = rows.reduce((n, r) => n + r.missed.length, 0);
    const extra = rows.reduce((n, r) => n + r.extra.length, 0);
    cards([["偏差提问数", rows.length], ["遗漏主题数", missed], ["误判主题数", extra], ["累计标签偏差", missed + extra]], box);
    notice(box, "以下记录用于人工复盘主题边界与补充易混淆问法；所有买家隐私字段均已完成脱敏处理。", "warning");
    const { field: searchLabel, input: search } = searchField("搜索提问");
    const typeField = selection("偏差类型", "", [["all", "全部偏差"], ["missed", "存在遗漏标签"], ["extra", "存在误判标签"], ["mixed", "主题错位"]], "all", "按偏差类型筛选");
    const select = typeField.querySelector("select");
    const list = el("div");
    box.append(el("search", { "aria-label": "筛选偏差样本" }, el("div.topic-filterbar", searchLabel, typeField)), list);
    const rowType = (r) => (r.missed.length && r.extra.length ? "mixed" : r.missed.length ? "missed" : "extra");
    const typeLabels = { missed: "遗漏标签", extra: "误判标签", mixed: "主题错位" };
    function render(page = 1) {
      list.replaceChildren();
      const q = search.value.trim().toLocaleLowerCase();
      const filtered = rows.filter((r) => (select.value === "all" || rowType(r) === select.value) && r.text.toLocaleLowerCase().includes(q));
      if (!filtered.length) empty(list, "当前筛选条件下暂无偏差样本。");
      for (const r of filtered.slice((page - 1) * 10, page * 10)) {
        const t = rowType(r);
        const card = el("article.topic-error-card",
          el("div.topic-meta", badge(typeLabels[t], t === "mixed" ? "bad" : "warning"), el("span.muted", `共 ${r.missed.length + r.extra.length} 处标签差异`)),
          el("h3", r.text),
          el("div.topic-label-row", el("span", "标准主题"), tags(r.expected, (x) => (r.missed.includes(x) ? "missed" : "good"))),
          el("div.topic-label-row", el("span", "模型预测"), tags(r.predicted, (x) => (r.extra.includes(x) ? "extra" : "good"))),
          el("p.muted", `遗漏：${r.missed.join("、") || "无"} · 误判：${r.extra.join("、") || "无"}`),
          el("p.muted", `样本来源：${sources[r.source] || r.source || "未记录"} · 复核进度：${reviews[r.review_status] || r.review_status || "未记录"}`));
        details(card, "查看模型预测得分与样本编号", `${r.id} · ${[...new Set([...r.expected, ...r.predicted])].map((x) => `${x} ${score(r.scores?.[x])}`).join(" · ")}`);
        list.append(card);
      }
      pager(list, page, Math.ceil(filtered.length / 10), filtered.length, render);
    }
    select.addEventListener("change", () => render());
    search.addEventListener("input", () => render());
    render();
  }

  const formatSize = (b) => typeof b !== "number" ? "—" : b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(1)} KB` : `${(b / 1048576).toFixed(1)} MB`;
  const inventory = (box, rows, regionLabel) => rows
    ? tabular(box, ["产物路径", "记录数", "文件大小", "最后更新时间", "状态"],
        rows.map((r) => [r.path, r.rows ?? "—", formatSize(r.size_bytes), date(r.modified_at), r.error || (r.present ? "已就绪" : "未生成")]), regionLabel)
    : empty(box, "当前暂无本地产物清单记录。");

  function dataArtifacts(report) {
    heading("模型与数据档案", "追溯分类器样本构成、数据集划分及训练配置参数。");
    section("只读运维档案", "本页仅展示本地模型与数据集元数据，不会触发模型训练或外部调用。").append(link("/acceptance", "← 返回运行概览", "topic-action"));
    const { inventory: inv } = report;
    const dataset = body(report, "dataset");
    const model = body(report, "model");
    const training = body(report, "training");
    const env = body(report, "environment");
    const cnt = (n) => inv?.corpus?.find((r) => r.path === n)?.rows;

    const lineage = section("样本流转规模", "按真实问题快照、预标注审定与近义分组顺序构建数据集，数据增强仅作用于训练集。");
    cards([
      ["脱敏问题快照", cnt("pool-20261013.jsonl"), "导出自历史未解提问池"],
      ["预标注 / 扩充样本", `${cnt("pool-prelabels.jsonl") ?? "—"} / ${cnt("synthetic-v1.jsonl") ?? "—"}`, "经抽样核验后冻结入库"],
      ["审定 / 近义分组", `${cnt("corpus-approved-v1.jsonl") ?? "—"} / ${cnt("corpus-grouped-v2.jsonl") ?? "—"}`, "按近义组隔离防止跨集泄漏"],
      ["训练 / 验证 / 测试集", dataset ? ["train", "val", "test"].map((k) => dataset.after_augmentation?.[k]?.size ?? "—").join(" / ") : "—", "按整组切分后仅扩充训练集"],
    ], lineage);
    if (report.review_summary?.present) notice(lineage, `人工抽审样本：${report.review_summary.samples} 条 · 批次状态：${report.review_summary.approved ? "已审定通过" : "待审定"}。`);
    inventory(lineage, inv?.corpus, "语料样本文件清单");

    const split = section("数据集划分与扩充明细");
    if (dataset) {
      tabular(split, ["数据分区", "扩充前条数", "扩充后条数", "处理策略"],
        [["train", "训练集"], ["val", "验证集"], ["test", "测试集"]].map(([k, t]) => [t, dataset.before_augmentation?.[k]?.size ?? "—", dataset.after_augmentation?.[k]?.size ?? "—", k === "train" ? "生成同义问法变体" : "严格冻结，不参与扩充"]),
        "数据集划分明细");
      notice(split, `跨集重复核查结果：${Object.entries(dataset.overlaps || {}).map(([k, v]) => `${k}：文本 ${v.texts} / 分组 ${v.groups}`).join("；") || "零重叠"}。`);
    } else empty(split, "暂无数据集划分清单。");
    inventory(split, inv?.dataset, "数据集分区文件清单");

    const artifacts = section("模型架构与推理参数", "模型权重、分词器、17 类主题词表与判定阈值共同构成线上分类配置。");
    if (model) {
      cards([["模型版本", model.model_version], ["判定阈值", model.threshold], ["可训练参数量", model.trainable_parameters?.toLocaleString("zh-CN")], ["最大序列长度", model.max_length]], artifacts);
      notice(artifacts, `底座模型：${model.base_model} · 共 ${model.labels?.length ?? "—"} 个业务主题标签；无具体主题达标时自动归入“其他”兜底。`);
    } else empty(artifacts, "尚未生成本地分类模型配置。");
    inventory(artifacts, inv?.model, "模型权重与配置文件清单");

    const train = section("训练轮次记录");
    if (training) {
      tabular(train, ["训练轮次", "验证集微平均 F1", "验证集宏平均 F1", "验证损失"],
        (training.history || []).filter((r) => typeof r.eval_micro_f1 === "number").map((r) => [r.epoch, score(r.eval_micro_f1), score(r.eval_macro_f1), score(r.eval_loss)]), "训练轮次验证指标");
      notice(train, `最佳验证微平均 F1：${score(training.best_metric)} · 选用检查点：${training.best_checkpoint || "未记录"}。`);
    } else empty(train, "暂无模型训练历史记录。");

    const exports = section("推理运行环境");
    if (env) tabular(exports, ["训练计算设备", "环境标识", "记录时间"], [[env.device, env.witness, date(env.timestamp)]], "训练环境记录");
    notice(exports, "分类服务基于 PyTorch / Transformers 提供本地 HTTP 推理接口。");

    const reports = section("评估与批次归档文件");
    inventory(reports, inv?.reports, "评估报告文件清单");
    [lineage, split, artifacts, train, exports, reports].forEach((b) => foldSection(b));
  }

  function overview(report, service, distribution) {
    heading("分类模型运行概览", "查看买家问题自动归类服务状态、批量处理进度与离线评估结论。");
    const model = body(report, "model");
    const evaluation = currentEval(report);
    const sameVersion = service.online && model?.model_version && service.model_version === model.model_version;
    cards([
      ["分类推理服务", service.online ? (sameVersion ? "在线就绪" : "版本待核对") : "离线批处理", "按批离线运行，不影响实时客服对话"],
      ["累计已归类", distribution?.total ?? "—", "已写入主题标签的买家提问"],
      ["待批量归类", distribution?.pending_merged ?? "—", "已完成同义归并的待分类问题"],
      ["测试集微平均 F1", evaluation ? score(evaluation.micro.f1) : "待评估", "独立离线测试集综合得分"],
    ]);

    const quality = section("分类质量核验");
    if (service.online && !sameVersion) notice(quality, "当前在线分类服务版本与本地模型配置版本不一致，建议先核对版本后再执行新批次归类。", "warning");
    if (!service.online) notice(quality, "分类推理采用离线按批运行模式（当前未常驻启动推理进程）；独立测试集评估报告与历史咨询热点可正常查阅。");
    const statuses = evaluation?.per_class.map((r) => grade(r, report)) || [];
    const failed = statuses.filter((x) => x.tone === "bad" || x.tone === "warning").length;
    const checked = statuses.filter((x) => x.tone !== "neutral").length;
    if (evaluation) {
      quality.append(
        badge(checked ? (failed ? "部分类目待优化" : "核心与常规类目全部达标") : "未配置达标线", checked ? (failed ? "warning" : "good") : "neutral"),
        el("p", `共核验 ${checked} 个核心与常规业务主题，其中 ${checked - failed} 个已达标，${failed} 个待补充训练样本或复核边界。`));
      notice(quality, `独立测试集共 ${evaluation.size} 条样本：${sourceSummary(evaluation.source_counts, "未记录构成")}。`);
    } else invalidReport(quality, report, "evaluation", "模型评估报告");
    quality.append(actionsRow(link("/acceptance/eval", "查看完整评估报告 →", "topic-action"), link("/acceptance/errors", "复核偏差样本 →", "topic-action")));

    const batch = section("最近一次批量归类");
    const last = report.batch;
    if (last?.present) {
      const names = { completed: "已完成", complete: "已完成", no_pending: "无待归类提问", waiting_for_batch: "等待积累批次", failed: "执行失败", started: "正在执行" };
      const failure = last.status === "complete" || last.status === "completed" || last.failed > 0 ? last.failed : ["no_pending", "waiting_for_batch"].includes(last.status) ? "未触发" : "待确认";
      tabular(batch, ["批次状态", "成功归类", "失败条数", "启动时间", "完成时间"],
        [[names[last.status] || "未知状态", last.saved, failure, date(last.started_at), last.finished_at ? date(last.finished_at) : "未记录"]], "最近批量归类记录");
      if (last.status === "started") notice(batch, "最近一次批量归类尚未写入完成时间，请先核查后台任务状态，避免重复触发。", "warning");
      if (last.model_version && last.model_version !== model?.model_version) notice(batch, "最近批次使用的模型版本与当前本地配置不同；已入库的历史归类标签保持不变。", "warning");
    } else empty(batch, "暂无批量归类执行记录。");
    if (distribution) notice(batch, `当前已归并待分类：${distribution.pending_merged} 条 · 累计未分类原始记录：${distribution.unclassified} 条。`);
    batch.append(actionsRow(link("/topics", "查看买家咨询热点 →", "topic-action primary"), link("/review", "前往知识审核 →", "topic-action")));

    const diagnostics = section("版本与阈值配置");
    tabular(diagnostics, ["配置项", "当前值"], [["在线服务模型版本", service.model_version || "未连接"], ["本地模型配置版本", model?.model_version || "未生成"], ["多标签判定阈值", model?.threshold ?? "未生成"]], "模型版本与阈值配置");
    diagnostics.append(link("/acceptance/data", "查看模型与数据档案 →", "topic-action"));
    foldSection(diagnostics);
  }

  async function refresh() {
    content.replaceChildren();
    setText("status", "正在同步最新数据…");
    byId("refresh").disabled = true;
    try {
      if (path === "/topics") await topics();
      else if (path === "/topics/questions") await questions();
      else {
        const report = await api("/api/acceptance/reports");
        if (path === "/acceptance/eval") evaluations(report);
        else if (path === "/acceptance/data") dataArtifacts(report);
        else if (path === "/acceptance/errors") errors(report);
        else {
          const [service, dist] = await Promise.all([api("/api/acceptance/service"), api("/api/topics/distribution").catch(() => null)]);
          overview(report, service, dist);
        }
      }
      setText("status", `数据已更新 · ${new Date().toLocaleTimeString("zh-CN", { hour12: false })}`);
    } catch (e) { setText("status", `读取失败：${e.message}`); }
    finally { byId("refresh").disabled = false; }
  }

  const addNav = (href, title, current, cls) => byId("subnav").append(el("a", { href, cls, "aria-current": current ? "page" : undefined }, title));
  (path.startsWith("/acceptance") ? subpages : [["/topics", "咨询热点分布"], ["/acceptance", "分类模型评估"]])
    .forEach(([href, title]) => addNav(href, title, href === path || (href === "/topics" && path === "/topics/questions")));
  if (path.startsWith("/acceptance")) {
    addNav("/acceptance/data", "模型与数据档案", path === "/acceptance/data", "topic-secondary-link");
    byId("countPolicy").hidden = true;
  }
  on("refresh", "click", refresh);
  refresh();
})();

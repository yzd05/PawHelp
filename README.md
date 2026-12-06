<div align="center">

<img src="docs/images/logo.svg" width="88" height="88" alt="PawHelp Logo" />

# PawHelp

**有据可查、答不出就拒答、动数据前先确认的电商智能客服与知识运营工作台**

**简体中文 (当前)** | [English Overview](#english-overview)

混合检索 + 重排 · 两道证据核验 · 选单与建单人工确认 · 实时逐字流式输出 · 6 个后台运营与评测页面

[**在线体验买家前台 ↗**](https://pawhelp-6iv3.onrender.com) · [**检索评测与运营后台 ↗**](https://pawhelp-6iv3.onrender.com/rag-eval) · [**架构决策记录 (ADR)**](#架构决策与文档索引) · [**评测说明**](evals/README.md) · [**业务数据接入**](docs/data-integration.md) · [**更新日志**](CHANGELOG.md) · [**贡献指南**](CONTRIBUTING.md)

[![Source checks](https://github.com/yzd05/PawHelp/actions/workflows/source-checks.yml/badge.svg)](https://github.com/yzd05/PawHelp/actions/workflows/source-checks.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
![Stack](https://img.shields.io/badge/stack-FastAPI%20%7C%20LangGraph%20%7C%20Milvus%202.6-1f2937)
[![Release: v0.3.0](https://img.shields.io/badge/release-v0.3.0-blue.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![M8ven Score](https://m8ven.ai/badge/mcp/yzd05-pawhelp-e9nxnf?variant=verified)](https://m8ven.ai/mcp/yzd05-pawhelp-e9nxnf?s=readme)

<p><sub>🟢 <strong>在线公开演示环境已就绪</strong> · 每个浏览器自动分配独立访客 ID 与 4 笔隔离演示订单（<code>#1001</code>~<code>#1004</code>），互不串号；后台默认只读并隐藏访客提问原文。如遇免费云实例偶发重启，首次访问冷启动约需 1~2 分钟。</sub></p>

<img src="docs/images/hero-showcase.webp" width="100%" alt="PawHelp 四幕核心能力演示：多单点选与流式回答、超纲问题拒答、提交工单二次确认、500题四路检索评测" />

<sub>以上演示动画录制自本仓库前端界面，循环展示 4 个核心场景：多单点选 + 实时流式回答 → 超纲问题老实拒答 → 提交工单前二次确认 → 500 题四路检索评测。演示店铺文档与订单均为虚构。</sub>

</div>

---

## 核心亮点

- **两道证据核验，答不出就老实拒答**：回答售后或商品规则前先过两关——第一关按**检索相关性阈值**筛掉跑题文档（本地 BGE 模型阈值 `0.174`、云端 API 阈值 `0.221`，并用配置指纹绑定，改动文档或换模型会自动提醒重校）；第二关由**轻量概率裁判（Jev）+ 大模型兜底**判断“现有文档够不够回答当前问题”（`403` 道评测题里 `92%` 由轻量裁判直接给结论，`77` 道独立留出题 `0` 误放、`0` 误拒）。生成完成后还会复核行内角标 `[1]`，杜绝模型自编售后条款。
- **查单不靠猜，建单先确认（两步人工确认）**：基于 LangGraph 状态图与 Checkpoint 持久化，在关键节点主动暂停把决定权交回买家——账号下有多笔订单且未指明单号时，先弹出订单卡片让买家点选；触发 `create_ticket` 等会修改数据库的操作前，先展示工单预览小票，买家未点确认前数据库零写入。
- **500 题四路检索与拒答量化基准**：基于 `16` 篇商品与售后文档（切分为 `97` 个知识块）构造 `500` 道评测题（`410` 道库内可答题 + `90` 道超纲拒答题）。采用**向量 + 关键词混合召回 + BGE 重排**后，取得 **Recall@5 `0.997`**、**总体 MRR `0.900`**、**口语提问 MRR `0.956`**、**超纲拒答准确率 `100%`（`90 / 90`）**。
- **多级缓存 + 并行提速，减少干等**：热门知识问答走 L1/L2 多级缓存，知识库一更新就按版本号自动失效，高频问答首字响应（TTFT）中位数从 `6.53s` 降至 **`63ms`（提速 `103x`）**；未命中缓存时把“检索/门控”与“答案生成”并行推进（门控不过立即中止输出，绝不把未审核的文字漏给用户），多单点选后的恢复首字中位数从 `17.13s` 降至 **`1.84s`（提速 `9.3x`）**，每条回复底部实时显示首字与总耗时。
- **答不出的问题自动回流，知识库越用越全**：前台拒答或被买家点踩的问题会自动进入审核队列，经聚类去重、人工修订与政策冲突检查后一键发布入库。**MySQL 8.4 保存唯一权威数据，Milvus 2.6 仅作为可随时重建的检索索引**，避免两边数据对不上；配套 `17` 类离线主题分类模型（独立测试集微平均 **F1 `0.953`**），帮助运营定位最常见的知识盲区。
- **业务能力 MCP 拆分解耦 + 公开演示防刷保护**：物流查询（`logistics`）与售后工单（`aftersales`）作为独立 Streamable HTTP MCP 服务接入，支持工具权限热更新与按会话租户隔离；公开演示模式内置单 IP 限流、全站每日调用上限、后台只读锁（隐藏访客原问）和 `X-Admin-Token` 管理员鉴权。

> [!NOTE]
> 仓库内置的 `16` 份业务文档与 `4` 笔演示订单均为虚构示例。替换为自有业务文档与订单接口后，混合检索、两步人工确认与两道证据核验均可直接复用（详见 [业务数据接入指南](docs/data-integration.md)）；但评测分数和相关性阈值依赖实际语料分布，更换知识库后请运行 `scripts/calibrate_evidence.py`（至少 30 条标注样本）重新校准，不要直接套用演示阈值。

---

## 视觉与功能导览

### 1. 两步人工确认：多单先选单 · 建单先预览

买家未指明订单号时，界面直接弹出订单选择卡片；查清签收时间与物流进度后，凡是提交售后工单这类写操作都会先弹出预览小票二次确认，取消则不产生任何数据库写入。

<p align="center">
  <img src="docs/images/interrupt-flow.png" width="100%" alt="多笔订单先选单，查完物流后，提交工单前弹出确认卡" />
</p>

### 2. 知识运营闭环：答不出转审 · 双库同步 · 成本与门控监控

前台未能回答的真实提问会自动汇入 `/review` 聚类修订，通过政策冲突检查后一键同步至 `/kb` 的 MySQL 与 Milvus 检索库，并在 `/observability` 按意图查看 Token 消耗和门控校准曲线。

<p align="center">
  <img src="docs/images/flywheel-showcase.webp" width="100%" alt="知识运营闭环演示：盲区提问聚类审核、MySQL与Milvus同步、成本统计与门控校准" />
</p>

### 3. 前后台实机界面与页面一览

<table width="100%">
  <tr>
    <th width="50%">买家问答与超纲拒答 (<code>/</code>)</th>
    <th width="50%">四路检索与生成评测 (<code>/rag-eval</code>)</th>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="docs/images/chat.png" width="100%" alt="买家问答与超纲拒答" /></td>
    <td width="50%" valign="top"><img src="docs/images/rag-eval.png" width="100%" alt="四路检索与生成评测" /></td>
  </tr>
  <tr>
    <th width="50%">知识库与向量同步管理 (<code>/kb</code>)</th>
    <th width="50%">待答问题聚类审核 (<code>/review</code>)</th>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="docs/images/kb.png" width="100%" alt="知识库管理" /></td>
    <td width="50%" valign="top"><img src="docs/images/review.png" width="100%" alt="待答问题审核" /></td>
  </tr>
</table>

| 页面名称 | 访问路径 | 主要功能 |
| :--- | :--- | :--- |
| **买家智能客服前台** | `/` | 多会话流式问答、多单点选、退款申请、工单二次确认、行内引用溯源与点赞/点踩反馈 |
| **知识库管理** | `/kb` | 管理 16 篇文档切块与向量同步、单条问答增删改、Markdown 批量查重导入、在线测试 4 种召回效果 |
| **待答问题审核** | `/review` | 将拒答与点踩提问聚类去重、对照原问修订标准答案、冲突检查后一键入库（公开演示隐藏访客原问） |
| **盲区主题分布** | `/topics` | 用离线分类模型统计未答问题在 17 个电商主题上的占比，找出最急需补文档的领域 |
| **RAG 质量评估** | `/rag-eval` | 展示 500 题四路检索得分、生成覆盖率与事实有据率，支持逐题查看召回证据并做人工复核 |
| **用量与门控看板** | `/observability` | 按业务意图统计 Token 消耗与预估成本、查看相关性阈值校准曲线和同配置历史评测趋势 |
| **分类模型验收** | `/acceptance` | 查看 17 类主题分类模型的离线微平均 F1（`0.9527`）及每个类目的精确率/召回率明细（`/acceptance/eval`） |

<details>
<summary><strong>架构与核心技术原理：两道核验、三层记忆与双库同步（点击展开）</strong></summary>

```mermaid
flowchart LR
    Q["买家提问"] --> U["理解上下文指代 + 意图分流"]
    U -->|"商品 / 售后规则"| KB["BGE-M3 向量 + BM25 关键词混合召回 + 重排"]
    KB --> G1{"第 1 关：检索相关性阈值"}
    G1 -->|"低于校准阈值"| REF["老实拒答 + 引导转人工 / 建工单"]
    G1 -->|"通过阈值"| G2{"第 2 关：Jev 轻量裁判 / 大模型核验"}
    G2 -->|"证据不够充分"| REF
    G2 -->|"证据充分"| ANS["实时逐字流式生成 + 引用角标复核"]
    U -->|"订单 / 物流 / 售后办理"| ORD["多单点选确认 → MCP 查单与物流 → 建工单预览确认"]
    REF -.->|"自动收集未答问题"| REV["后台聚类修订 → 冲突检查入库"]
    REV -.-> KB
```

1. **第 1 关：检索相关性门槛（[ADR 0003](docs/adr/0003-calibrated-evidence-gate-and-jev-routing.md)）**
   综合 Top-1 重排分、有效召回片段得分和前两名分差计算相关性分数，低于人工标注集校准出的阈值（本地 BGE `0.174`、云端 SiliconFlow API `0.221`）就直接拦截拒答。阈值文件内置配置指纹（`scoring_fingerprint`）：一旦知识文档、切块规则、重排模型或运行模式发生变化，旧阈值会自动停用并告警，避免线上悄悄误判。
2. **第 2 关：证据充分度核验与 Jev 轻量分流（[ADR 0003](docs/adr/0003-calibrated-evidence-gate-and-jev-routing.md)）**
   即使搜到的文档主题相关，也未必足够回答具体问题（例如文档只写“电子类保修 12 个月”，需要判断“宠物饮水机”是否适用且不含易损滤芯）。开启 `EVIDENCE_JUDGE=jev` 后，先由轻量概率裁判接口（Jev）快速打分：把握高（`>= 0.60`）直接放行、把握低（`<= 0.05`）直接拒答，只有中间不确定区间（`0.05 ~ 0.60`）或网络异常时才回退给大模型复核——在 `403` 道评测题上 `92%` 无需再调大模型，`77` 道独立留出题零误放、零误拒（意图分类复核实验未见额外收益，因此没有冗余接入，详见 ADR 0003）。
3. **三层多轮会话记忆（[ADR 0004](docs/adr/0004-immutable-three-layer-session-memory.md)）**
   严格遵守模型上下文 Token 预算：最近几轮保留完整对话和工具返回原文，中间轮次压缩成结构化工具摘要，更早的历史异步归纳为会话摘要。买家追问“那单到哪了”“它能退吗”时既能准确理解指代，又不会因为对话变长撑爆窗口。
4. **MySQL 存真数据、Milvus 当可重建索引（[ADR 0001](docs/adr/0001-mysql-authority-and-milvus-derived-index.md)）+ 确定性工作流（[ADR 0002](docs/adr/0002-deterministic-graph-and-two-stage-interrupts.md)）**
   所有知识块的增删改、版本状态与审核关联均以 MySQL 事务为准，Milvus 仅作为按同步状态（`vectorize_status`）派生出来的检索索引，随时可以重建和对账，从结构上消除跨库双写不一致风险。

</details>

---

## 500 题检索与拒答基准评测

基于 `16` 份业务文档（切分为 `97` 个知识块）构造 `500` 道评测题，包含 `410` 道库内可答题和 `90` 道库外超纲拒答题，4 种检索方案在同一批题目上的实测结果如下：

> 指标速览：**Recall@5** 看“前 5 条结果里有没有召回正确答案”（越接近 1 越不容易漏）；**MRR** 看“正确答案排得够不够靠前”（排第 1 得 1 分、第 2 得 0.5 分，越高越精准）。

| 检索方案 | Recall@5 | 总体 MRR | 口语提问 MRR | 多要点综合 Recall@5 | 故障码与型号 MRR | 超纲正确拒答率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯向量检索 `dense` | 0.980 | 0.859 | 0.903 | 0.947 | 0.897 | — |
| 纯关键词 `bm25` | 0.976 | 0.842 | 0.842 | 0.947 | **0.930** | — |
| 混合召回 `hybrid` (RRF) | 0.983 | 0.866 | 0.905 | 0.952 | 0.906 | — |
| **混合召回 + 重排 `hybrid_rerank`** | **0.997** | **0.900** | **0.956** | **0.992** | 0.904 | **100% (`90/90`)** |

- **综合表现最好的是 `hybrid_rerank`**：总体 MRR 达到 `0.900`，口语化提问 MRR 达到 `0.956`（比纯关键词 BM25 高 `+0.114`），多要点综合题 Recall@5 达 `0.992`。
- **为什么要混用关键词 BM25**：遇到 `MH-LP100` 这类设备型号或故障码时，纯向量检索容易对精确字符不敏感，纯 BM25 的 MRR 反而是最高的（`0.930`）。混合检索（RRF）融合两路结果后再重排，兼顾了口语理解和精确型号匹配。
- 题集分层方法、留出集纪律与完整实验报告见 [evals/README.md](evals/README.md) 与 [reports/retrieval-evaluation.md](reports/retrieval-evaluation.md)。

---

## 快速启动与部署

提供 **Docker 全栈一键启动** 和 **本机 `uv` 源码开发启动** 两种方式，按需求二选一：

### 方式一：Docker 全栈一键部署（推荐快速体验与服务器部署，免装 Python / uv）

只需安装 **Docker**。复制 `.env.example` 为 `.env`（Windows PowerShell 可执行 `Copy-Item .env.example .env`），填入兼容 OpenAI 协议的模型参数 `CHAT_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY` 以及 BGE 向量重排接口密钥 `RETRIEVAL_API_KEY`（默认走轻量云端 API 镜像，免下载 `3.3 GB` 本地模型权重；若需离线内嵌 CPU 模型，可在命令前加 `LOCAL_BGE_MODELS=1 CONTAINER_RETRIEVAL_BACKEND=local`），运行：

```bash
docker compose --profile full up -d --build --wait
```

容器会自动连通内部的 `mysql:3306` 与 `milvus:19530`，依次完成数据库迁移、首次知识库导入与向量化，并拉起两个 MCP 服务和主站。启动完成后：
- 买家前台：<http://127.0.0.1:8000/>
- 运营与评测后台：<http://127.0.0.1:8000/rag-eval>（Docker 环境下后台默认开启只读保护，点左下角「设置访问凭证」输入 `.env` 中的 `ADMIN_TOKEN`，未填时默认为 `pawhelp-local-docker`，即可解锁全部编辑操作）

### 方式二：本机 `uv` 源码开发启动（推荐改代码调试或本机 GPU 加速）

需安装 **Python 3.12+**、**[uv](https://docs.astral.sh/uv/)** 与 **Docker**（容器跑 MySQL 与 Milvus，Python 应用跑在本机）。

- 首次使用本地检索模式会下载约 `3.3 GB` 的 `BAAI/bge-m3` 与 `BAAI/bge-reranker-v2-m3` 权重，国内网络可设置 `HF_ENDPOINT=https://hf-mirror.com`；
- 如果本机设置过 `UV_INDEX_URL` 等全局镜像变量，执行 `--locked` 前请先清除，避免与锁文件校验冲突。

```bash
uv sync --locked
uv run --locked pawhelp-start --bootstrap
```

如果需要分步排查启动问题，也可以按顺序手动执行与上面完全等价的命令（本机 `127.0.0.1` 直连自动免密解锁后台写操作）：

```bash
docker compose up -d --wait mysql etcd minio milvus && uv run --locked alembic upgrade head
uv run --locked python -m scripts.ingest_knowledge && uv run --locked python -m scripts.vectorize_knowledge
uv run --locked python -m scripts.start
```

更多无 GPU 云托管配置（`render.yaml`）与限流参数说明见 [运行与部署指南](docs/operations.md)。

<details>
<summary><strong>常用校验命令与项目目录结构（点击展开）</strong></summary>

#### 常用校验与评测命令

- 运行离线单元测试与集成测试（内置假模型，不消耗外部 API Key）：`uv run --locked pytest -q`
- 校验全仓 Python 语法、配置与依赖源合规：`uv run --locked python scripts/check_sources.py`
- 校验全部前端脚本语法：`node scripts/check_frontend.cjs`
- 重跑 500 题检索与生成评测：`uv run --locked python -m scripts.run_retrieval_evals`
- 重新校准证据相关性阈值：`uv run --locked python -m scripts.calibrate_evidence`

#### 核心目录结构

```text
PawHelp/
├── app/
│   ├── workflow/       LangGraph 对话流程：指代理解、意图分流、选单与建单两步确认、流式输出、三层记忆
│   ├── knowledge/      Markdown 切块、BGE 向量/BM25 混合检索、重排、两道核验、查重与冲突检查
│   ├── tools/          订单、物流、退款与工单工具注册、权限策略热更新与超时重试执行
│   ├── api/            FastAPI HTTP/SSE 流式接口、公开只读保护、本机免密与管理口令鉴权
│   ├── evaluation/     四路检索评测、门控阈值校准报表与题集对齐检查
│   ├── topics/         未答问题 17 类主题分类与归类汇总统计
│   └── static/         零构建原生前端：买家客服前台与 6 个后台运营评测页面
├── mcp_servers/        独立 Streamable HTTP MCP 服务（logistics 物流查询 / aftersales 售后工单）
├── config/             工具权限策略与本地/云端双后端的证据门控校准配置
├── knowledge/          16 篇演示电商售后规则、商品 FAQ 与智能设备排障手册
├── evals/              500 题检索评测集、意图分类评测集与知识冲突测试集
├── docs/               架构决策记录（ADR 0001~0004）、运维部署、业务数据接入与分类模型说明
└── tests/              工作流、MCP 隔离、公开部署防线、数据库与前端契约测试套件
```

</details>

---

## 架构决策与文档索引

- **架构与设计决策**：[全局上下文 (`CONTEXT.md`)](CONTEXT.md) · [模块职责说明](docs/project-structure.md) · [ADR 0001 MySQL 权威源与 Milvus 派生索引](docs/adr/0001-mysql-authority-and-milvus-derived-index.md) · [ADR 0002 确定性状态图与两步人工确认](docs/adr/0002-deterministic-graph-and-two-stage-interrupts.md) · [ADR 0003 两道证据核验与 Jev 轻量分流](docs/adr/0003-calibrated-evidence-gate-and-jev-routing.md) · [ADR 0004 三层多轮会话记忆](docs/adr/0004-immutable-three-layer-session-memory.md)
- **评测、运维与协作**：[评测集构造与留出纪律](evals/README.md) · [完整评测报告](reports/retrieval-evaluation.md) · [运行与部署指南](docs/operations.md) · [自有业务数据接入](docs/data-integration.md) · [17 类主题分类模型](docs/topic-classifier.md) · [贡献指南](CONTRIBUTING.md) · [安全策略](SECURITY.md) · [更新日志](CHANGELOG.md) · [MIT License](LICENSE)

---

## English Overview

**PawHelp** is a reliability-first e-commerce customer-support agent and knowledge operations workbench built with **FastAPI**, **LangGraph**, **MySQL 8.4**, **Milvus 2.6**, and **Streamable HTTP MCP** microservices:

- **Grounded Answers & Honest Refusals**: Combines `BAAI/bge-m3` dense + BM25 hybrid retrieval with `bge-reranker-v2-m3` reranking, protected by two checks before answering—a calibrated relevance threshold (`0.174` local / `0.221` hosted API, locked by a `scoring_fingerprint`) and a lightweight probability judge (`Jev`) with LLM fallback (`92%` direct Jev resolution across 403 cases, `0` false accepts/rejects on 77 hold-out cases)—plus post-generation `[n]` citation checks.
- **Two-Step Human Confirmation**: Pauses the LangGraph workflow to render an interactive order picker whenever multiple orders match, and requires explicit buyer confirmation via a preview receipt card before executing state-changing MCP tools such as `create_ticket`.
- **Quantified Retrieval & Closed-Loop Knowledge Ops**: Evaluated on a 500-case benchmark (`410` answerable + `90` out-of-scope refusal questions), reaching **`0.997` Recall@5**, **`0.900` overall MRR**, **`0.956` colloquial MRR**, and **`100%` (`90/90`) out-of-scope refusal accuracy**, paired with six operator consoles (`/kb`, `/review`, `/topics`, `/rag-eval`, `/observability`, `/acceptance`) that turn unanswered buyer questions into conflict-checked, vectorized knowledge.
- **Live Demo**: Try the customer chat at <https://pawhelp-6iv3.onrender.com> and the read-only evaluation & operations console at <https://pawhelp-6iv3.onrender.com/rag-eval> (each browser gets an isolated visitor UUID and 4 demo orders; if the free instance restarts, initial cold start takes ~1–2 minutes).

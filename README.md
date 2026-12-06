<div align="center">

<img src="docs/images/logo.svg" width="88" height="88" alt="PawHelp Logo" />

# PawHelp

**有据可查、无据拒答、写前必问的电商智能客服与知识闭环工作台**

**简体中文 (当前)** | [English Overview](#english-overview)

混合检索 + BGE 重排 · 校准门控 + Jev 双重核验 · 多单点选与建单二次确认 · 实时逐字流式与耗时遥测 · 6 大知识运营与评测后台

[**在线体验买家前台 ↗**](https://pawhelp-6iv3.onrender.com) · [**检索评测与运营后台 ↗**](https://pawhelp-6iv3.onrender.com/rag-eval) · [**架构决策记录 (ADR)**](#架构决策与文档索引) · [**评测说明**](evals/README.md) · [**业务数据接入**](docs/data-integration.md) · [**更新日志**](CHANGELOG.md) · [**贡献指南**](CONTRIBUTING.md)

[![Source checks](https://github.com/yzd05/PawHelp/actions/workflows/source-checks.yml/badge.svg)](https://github.com/yzd05/PawHelp/actions/workflows/source-checks.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
![Stack](https://img.shields.io/badge/stack-FastAPI%20%7C%20LangGraph%20%7C%20Milvus%202.6-1f2937)
[![Release: v0.3.0](https://img.shields.io/badge/release-v0.3.0-blue.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![M8ven Score](https://m8ven.ai/badge/mcp/yzd05-pawhelp-e9nxnf?variant=verified)](https://m8ven.ai/mcp/yzd05-pawhelp-e9nxnf?s=readme)

<p><sub>🟢 <strong>在线公开演示环境已就绪</strong> · 每个浏览器自动分配独立访客 ID 与 4 笔隔离演示订单（<code>#1001</code>~<code>#1004</code>），互不串扰；后台默认开放只读指标并隐藏访客提问原文。免费云实例若遇休眠冷启动，首次唤醒约需 40~60 秒。</sub></p>

<img src="docs/images/hero-showcase.webp" width="100%" alt="PawHelp 四幕核心能力动态演示：多单点选逐字流式、两级证据门控拒答、建工单二次确认小票、500题四路检索评测" />

<sub>以上动态画幅由离线渲染舞台直接载入本仓库前端样式逐帧合成（四幕循环：多单点选与实时逐字流 → 两级门控拦截拒答 → 建工单二次确认小票 → 500 题四路检索评测）。演示店铺文档与订单数据均为虚构。</sub>

</div>

---

## 核心亮点

- **两级证据门控，无据直接拒答**：知识问答在生成前依次经过「重排相关性校准门控」（本地 BGE 阈值 `0.174`、托管 API 阈值 `0.221`，由 `scoring_fingerprint` 哈希绑定文档与模型配置，失配自动告警回退）与「Jev / 大模型充分度核验」（在 `403` 道评测题上 `92%` 由 Jev 直接给出结论，`77` 道独立留出验证题 `0` 误放 `0` 误拒）；生成后二次核验行内角标 `[n]`，杜绝模型自编售后政策。
- **双阶段状态图中断，写操作零误触**：基于 LangGraph 确定性状态图与 Checkpoint 持久化设置两道交互中断：买家名下有多笔订单且未指明单号时，先弹出选单卡片防猜单；触发 `create_ticket` 等写操作前，先渲染「待确认售后工单小票」，买家未点击确认前数据库零写入。
- **500 题四路同口径检索与拒答基准**：基于 `16` 篇售后与商品文档（切分为 `97` 个知识块）构建 `500` 道评测题（`410` 道可答题 + `90` 道超纲拒答题）。`混合召回 + BGE 重排` 取得 **Recall@5 `0.997`**、**总体 MRR `0.900`**、**口语提问 MRR `0.956`**、**超纲无依据正确拒答率 `100%`（`90 / 90`）**。
- **版本化多级缓存、故障关闭式投机并行与实时耗时遥测**：知识库写入口自动驱动 `KnowledgeRevisionTracker` 版本号失效（L1 答案缓存 + L2 检索/改写/向量缓存，高频知识问答中位首字 `6.53s -> 63ms`，提速 **`103x`**）；冷请求将首轮意图与检索并行、二阶门控与回答生成投机重叠（未通过门控即刻取消、零 token 泄露），配合多轮融合理解与自适应政策扩写，订单选单恢复首字中位数累计由 `17.13s` 降至 **`1.84s`**（提速 **`9.3x`**），消息底部等宽计时条实时呈现首字延迟与总耗时。
- **盲区知识飞轮与 MySQL + Milvus 双写一致**：前台未命中依据或买家点踩的真实提问自动汇总至审核队列，经聚类去重、标准答案修订与政策冲突预检后，以 **MySQL 8.4 为唯一权威事实源**派生同步 **Milvus 2.6 稠密向量与 BM25 混合索引**；配套 `17` 类主题分类模型（独立测试集微平均 **F1 `0.953`**）量化未答知识盲区。
- **Streamable HTTP MCP 业务解耦与公开只读防护**：物流轨迹（`logistics`）与售后工单（`aftersales`）通过独立 Streamable HTTP MCP 服务接入，支持工具权限策略热加载与会话租户隔离；公开演示模式内置 IP 滑动窗口与全局日预算限流、待审原问隐私锁及常量时间 `X-Admin-Token` 管理鉴权。

> [!NOTE]
> 仓库内置的 `16` 份业务文档与 `4` 笔演示订单均为虚构示例。替换为自有业务文档与订单接口后，混合检索、状态图中断与两道门控均可直接复用（详见 [业务数据接入指南](docs/data-integration.md)）；但评测分数与相关性门控阈值依赖具体语料分布，更换知识库后请使用 `scripts/calibrate_evidence.py`（至少 30 条标注样本）重新校准，切勿直接沿用演示阈值。

---

## 视觉与功能导览

### 1. 两次确定性中断：多单先选单 · 写前先确认

买家未指定订单号时自动唤起可视化订单卡片；查清订单签收时效与物流轨迹后，涉及登记工单等写状态动作必须经确认小票二次放行，取消则零副作用返回。

<p align="center">
  <img src="docs/images/interrupt-flow.png" width="100%" alt="多笔订单先选单，查完物流后，提交工单前弹出确认卡" />
</p>

### 2. 知识运营闭环工作台：盲区转审 · 双写索引 · 成本与门控看板

从前台超纲拒答收集真实盲区原问，在 `/review` 聚类修订并校验冲突后一键发布至 `/kb` 混合向量库，同时在 `/observability` 按业务意图追踪 Token 成本并监控门控校准曲线。

<p align="center">
  <img src="docs/images/flywheel-showcase.webp" width="100%" alt="知识运营闭环动态演示：盲区提问聚类审核、MySQL与Milvus双写一致、成本台账与门控校准" />
</p>

### 3. 前后台实机界面与路由矩阵

<table width="100%">
  <tr>
    <th width="50%">知识问答与超纲拒答 (<code>/</code>)</th>
    <th width="50%">四路检索与生成评测 (<code>/rag-eval</code>)</th>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="docs/images/chat.png" width="100%" alt="知识问答与超纲拒答" /></td>
    <td width="50%" valign="top"><img src="docs/images/rag-eval.png" width="100%" alt="检索与生成评测" /></td>
  </tr>
  <tr>
    <th width="50%">知识库与向量同步管理 (<code>/kb</code>)</th>
    <th width="50%">待答盲区聚类审核 (<code>/review</code>)</th>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="docs/images/kb.png" width="100%" alt="知识库管理" /></td>
    <td width="50%" valign="top"><img src="docs/images/review.png" width="100%" alt="待答问题审核" /></td>
  </tr>
</table>

| 页面名称 | 访问路径 | 核心职责与权限边界 |
| :--- | :--- | :--- |
| **买家智能客服前台** | `/` | 多会话流式问答、多单点选、退款申请、工单二次确认、行内引用溯源与有帮助反馈 |
| **知识库管理** | `/kb` | 16 篇官方文档切块预览与同步、问答单条增删改、Markdown 批量查重导入、在线四路召回调试 |
| **知识审核流** | `/review` | 低置信度与点踩原问聚类归并、快照对照修订、冲突预检发布入库（公开演示默认隐藏访客原问） |
| **主题分布** | `/topics` | 未答盲区提问在 17 个电商业务主题上的占比分布与归类批次统计 |
| **RAG 质量评估** | `/rag-eval` | 500 题四路检索召回对比、生成覆盖率与事实有据率、争议样本人工复核台账与逐题四路证据审计 |
| **用量与门控看板** | `/observability` | 按业务意图汇总 Token 消耗与预估成本、证据相关性校准扫描曲线、同配置历史评测趋势 |
| **分类模型验收** | `/acceptance` | 17 类主题分类模型离线微平均 F1（`0.9527`）核验与逐类目精确率/召回率明细（`/acceptance/eval`） |

<details>
<summary><strong>架构与工程细节：两级证据门控、三层不可变记忆与 MCP 隔离（点击展开）</strong></summary>

```mermaid
flowchart LR
    Q["买家提问"] --> U["指代消解 + 意图路由"]
    U -->|"商品 / 售后规则"| KB["BGE-M3 稠密 + BM25 混合召回 + Rerank"]
    KB --> G1{"第 1 关：校准相关性门控"}
    G1 -->|"低于校准阈值"| REF["零编造拒答 + 转人工 / 建工单"]
    G1 -->|"通过阈值"| G2{"第 2 关：Jev / LLM 充分度核验"}
    G2 -->|"前置条件不足"| REF
    G2 -->|"证据充分"| ANS["实时逐字流式生成 + 角标校验"]
    U -->|"订单 / 物流 / 售后办理"| ORD["多单点选中断 → MCP 查单与物流 → 建工单确认小票"]
    REF -.->|"低置信度记录"| REV["后台聚类审核修订 → 冲突校验入库"]
    REV -.-> KB
```

1. **第 1 关：可验证的相关性预筛门控（[ADR 0003](docs/adr/0003-calibrated-evidence-gate-and-jev-routing.md)）**
   综合 Top-1 重排分、有效召回块加权强度与 Top1-Top2 边际分差计算预筛分，低于在人工标注集上扫描选定的阈值（本地 BGE 模型 `0.174`，托管 SiliconFlow API 后端 `0.221`）直接拦截拒答。阈值文件内置 `scoring_fingerprint`：一旦知识文档、切块策略、重排模型或后端模式发生变更，未校准组合会自动停用告警，防止静音失配。
2. **第 2 关：条件充分度核验与 Jev 分流（[ADR 0003](docs/adr/0003-calibrated-evidence-gate-and-jev-routing.md)）**
   即便文档主题相关，仍需核验是否足以回答具体商品或场景（例如文档写明「电子类商品保修 12 个月」，需判断「宠物饮水机」是否适用且排除易损滤芯）。启用 `EVIDENCE_JUDGE=jev` 后，Jev 概率 `>= 0.60` 直接放行、`<= 0.05` 直接拒答，仅 `0.05 ~ 0.60` 灰区或网络异常回退大模型复核：在 `403` 道评测题上直判率达 `92%`，`77` 道独立留出题零误放零误拒（意图分类复核实验与原方案持平故未冗余引入，详见 ADR 0003）。
3. **三层不可变多轮会话记忆（[ADR 0004](docs/adr/0004-immutable-three-layer-session-memory.md)）**
   严格遵守模型窗口 Token 预算：近期轮次保留完整工具观察与问答原文，中段轮次压缩为结构化工具摘要，超长历史异步滚动归纳为会话摘要，确保追问「那单到哪了」「它能退吗」时指代消解准确且不撑爆上下文。
4. **MySQL 权威事实源与 Milvus 派生索引（[ADR 0001](docs/adr/0001-mysql-authority-and-milvus-derived-index.md)）+ 确定性图编排（[ADR 0002](docs/adr/0002-deterministic-graph-and-two-stage-interrupts.md)）**
   所有知识块的增删改、版本状态与审核关联均以 MySQL 事务为准，Milvus 仅作为可随时由 `vectorize_status` 重建与对账的派生检索视图，消除跨库双写不一致隐患。

</details>

---

## 500 题检索与拒答基准评测

基于 `16` 份业务文档（切分为 `97` 个标准知识块）构造 `500` 道评测题，含 `410` 道库内可答题与 `90` 道库外超纲拒答题，四条检索路线同口径对照结果如下：

| 检索策略 | Recall@5 | 总体 MRR | 口语提问 MRR | 多要点综合 Recall@5 | 故障码与型号 MRR | 超纲正确拒答率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯向量检索 `dense` | 0.980 | 0.859 | 0.903 | 0.947 | 0.897 | — |
| 纯关键词 `bm25` | 0.976 | 0.842 | 0.842 | 0.947 | **0.930** | — |
| 混合召回 `hybrid` (RRF) | 0.983 | 0.866 | 0.905 | 0.952 | 0.906 | — |
| **混合召回 + 重排 `hybrid_rerank`** | **0.997** | **0.900** | **0.956** | **0.992** | 0.904 | **100% (`90/90`)** |

- **综合最优路线**：`hybrid_rerank` 在总体 MRR（`0.900`）与口语化表达（MRR `0.956`，较纯 BM25 提升 `+0.114`）上显著领先，且多要点复合题 Recall@5 达 `0.992`。
- **精确标识符特征**：针对 `MH-LP100` 等设备型号或故障代码，纯 `bm25` 精确词频匹配单路 MRR 达 `0.930`，混合 RRF 正是吸收了该路信号以弥补稠密向量的字符级钝化。
- 题集分层方法、留出集纪律与完整实验报告见 [evals/README.md](evals/README.md) 与 [reports/retrieval-evaluation.md](reports/retrieval-evaluation.md)。

---

## 快速启动与部署

提供 **「Docker 全栈一键部署」** 与 **「本机 `uv` 源码开发启动」** 两种模式，按场景二选一即可：

### 方式一：Docker 全栈一键部署（推荐快速体验与云服务器托管 · 宿主机免装 Python / uv）

仅需安装 **Docker**。复制 `.env.example` 为 `.env`（Windows PowerShell 可执行 `Copy-Item .env.example .env`），填入兼容 OpenAI 协议的模型 `CHAT_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY` 以及 BGE 向量重排接口密钥 `RETRIEVAL_API_KEY`（默认构建轻量镜像，免下载 `3.3 GB` 本地模型权重；若需离线内嵌 CPU 检索模型，可在命令前附加 `LOCAL_BGE_MODELS=1 CONTAINER_RETRIEVAL_BACKEND=local`），执行：

```bash
docker compose --profile full up -d --build --wait
```

容器内网会自动连通 `mysql:3306` 与 `milvus:19530`，依次完成数据库迁移、首次知识库导入向量化，并在应用容器内守护双 MCP 服务与主站。启动后访问 <http://127.0.0.1:8000/> 进入买家前台；访问 <http://127.0.0.1:8000/rag-eval> 进入后台（Docker 网桥模式下默认开启只读保护，点击左下角「设置访问凭证」输入 `.env` 中的 `ADMIN_TOKEN`，未填时默认为 `pawhelp-local-docker`，即可解锁全部后台写操作）。

### 方式二：本机 `uv` 源码开发启动（推荐改代码热重载与本机 GPU 加速）

依赖 **Python 3.12+**、**[uv](https://docs.astral.sh/uv/)** 与 **Docker**。底层存储运行在容器中，Python 进程直接运行在宿主机虚拟环境（首次以本地检索模式启动会下载约 `3.3 GB` 的 `BAAI/bge-m3` 与 `BAAI/bge-reranker-v2-m3` 权重，国内网络可配置 `HF_ENDPOINT=https://hf-mirror.com`；若本机曾设置 `UV_INDEX_URL` 等全局镜像变量，执行 `--locked` 前请先清除以免与锁文件源校验冲突）：

```bash
uv sync --locked
uv run --locked pawhelp-start --bootstrap
```

如需单独排错或手动拆解执行基础设施迁移与导库，也可运行与上方脚本完全等价的分步命令（本机 `127.0.0.1` 同源直连自动免密解锁后台写操作）：

```bash
docker compose up -d --wait mysql etcd minio milvus && uv run --locked alembic upgrade head
uv run --locked python -m scripts.ingest_knowledge && uv run --locked python -m scripts.vectorize_knowledge
uv run --locked python -m scripts.start
```

更多无卡云托管蓝图（`render.yaml` Blueprint）与生产限流配置详见 [运行与部署指南](docs/operations.md)。

<details>
<summary><strong>常用开发校验命令与仓库目录结构（点击展开）</strong></summary>

#### 常用校验与评测命令

- 运行全量离线单测与集成测试（内置假模型，无需消耗外部 API Key）：`uv run --locked pytest -q`
- 校验全仓 Python 语法、配置与锁文件源合规：`uv run --locked python scripts/check_sources.py`
- 校验全部前端静态脚本语法：`node scripts/check_frontend.cjs`
- 重跑检索与生成基准评测：`uv run --locked python -m scripts.run_retrieval_evals`
- 重新扫描校准证据相关性门控阈值：`uv run --locked python -m scripts.calibrate_evidence`

#### 核心目录结构

```text
PawHelp/
├── app/
│   ├── workflow/       LangGraph 对话编排：指代消解、意图分流、选单与建单双中断、流式输出、三层记忆
│   ├── knowledge/      Markdown 语义切分、BGE 稠密/BM25 混合检索、重排、两级门控、入库查重与冲突核验
│   ├── tools/          订单、物流、退款与工单工具注册表、权限策略热加载与超时重试执行器
│   ├── api/            FastAPI HTTP/SSE 流式路由、公开只读保护、同源免密与常量时间令牌鉴权
│   ├── evaluation/     四路检索评测运行器、门控校准报表与台账对齐核验
│   ├── topics/         未答盲区提问 17 类主题分类与池化统计
│   └── static/         零构建原生前端：买家客服前台与 6 大知识运营评测工作台
├── mcp_servers/        独立 Streamable HTTP MCP 服务（logistics 物流查询 / aftersales 售后工单）
├── config/             工具权限策略与本地/API 双后端证据门控校准快照
├── knowledge/          16 篇演示电商政策条款、商品 FAQ 与智能设备售后排障手册
├── evals/              500 题检索评测集、意图分类评测集与知识冲突测试集
├── docs/               架构决策记录（ADR 0001~0004）、运维部署、业务数据接入与分类模型文档
└── tests/              全链路工作流、MCP 隔离、公开部署防线、数据库与前端契约测试套件
```

</details>

---

## 架构决策与文档索引

- **架构与领域设计**：[全局上下文 (`CONTEXT.md`)](CONTEXT.md) · [模块职责说明](docs/project-structure.md) · [ADR 0001 MySQL 权威源与 Milvus 派生索引同步](docs/adr/0001-mysql-authority-and-milvus-derived-index.md) · [ADR 0002 确定性状态图与双阶段交互中断](docs/adr/0002-deterministic-graph-and-two-stage-interrupts.md) · [ADR 0003 校准证据门控与 Jev 充分度分流](docs/adr/0003-calibrated-evidence-gate-and-jev-routing.md) · [ADR 0004 不可变三层多轮会话记忆](docs/adr/0004-immutable-three-layer-session-memory.md)
- **评测、运维与协作**：[评测集构造与实验纪律](evals/README.md) · [完整评测报告](reports/retrieval-evaluation.md) · [运行与公开部署](docs/operations.md) · [自有业务数据接入](docs/data-integration.md) · [17 类主题分类模型](docs/topic-classifier.md) · [贡献指南](CONTRIBUTING.md) · [安全策略](SECURITY.md) · [更新日志](CHANGELOG.md) · [MIT License](LICENSE)

---

## English Overview

**PawHelp** is a reliability-first e-commerce customer-support agent and knowledge operations workbench built with **FastAPI**, **LangGraph**, **MySQL 8.4**, **Milvus 2.6**, and **Streamable HTTP MCP** microservices:

- **Grounded Answers & Honest Refusals**: Combines `BAAI/bge-m3` dense + BM25 hybrid retrieval with `bge-reranker-v2-m3` reranking, gated by a calibrated relevance threshold (`0.174` local / `0.221` hosted API, locked by `scoring_fingerprint`) and a Jev/LLM sufficiency check (`92%` direct Jev resolution across 403 cases, `0` false accepts/rejects on 77 hold-out cases) plus post-generation `[n]` citation verification.
- **Two-Stage Deterministic Interrupts**: Pauses the LangGraph workflow to render an interactive order picker whenever multiple orders match, and requires explicit buyer confirmation via a preview receipt card before executing state-mutating MCP tools such as `create_ticket`.
- **Quantified Retrieval & Closed-Loop Flywheel**: Evaluated on a 500-case benchmark (`410` answerable + `90` out-of-scope refusal questions), achieving **`0.997` Recall@5**, **`0.900` overall MRR**, **`0.956` colloquial MRR**, and **`100%` (`90/90`) out-of-scope refusal accuracy**, paired with six operator consoles (`/kb`, `/review`, `/topics`, `/rag-eval`, `/observability`, `/acceptance`) to turn unanswered buyer questions into conflict-checked, vectorized knowledge.
- **Live Demo**: Try the customer chat at <https://pawhelp-6iv3.onrender.com> and the read-only evaluation & operations console at <https://pawhelp-6iv3.onrender.com/rag-eval> (each browser receives an isolated visitor UUID and demo orders; free-tier cold start takes ~40–60 seconds after idle).

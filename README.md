# PawHelp

[![Source checks](https://github.com/yzd05/PawHelp/actions/workflows/source-checks.yml/badge.svg)](https://github.com/yzd05/PawHelp/actions/workflows/source-checks.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release: v0.2.0](https://img.shields.io/badge/release-v0.2.0-blue.svg)](CHANGELOG.md)
[![M8ven Score](https://m8ven.ai/badge/mcp/yzd05-pawhelp-e9nxnf?variant=verified)](https://m8ven.ai/mcp/yzd05-pawhelp-e9nxnf?s=readme)

宠物用品店的电商客服 Agent，用 FastAPI、LangGraph、MySQL 8.4 和 Milvus 2.6 实现。前台能回答售后政策和商品问题、查订单和物流、登记售后工单；后台用来维护知识库和查看检索评测。

在线体验：<https://pawhelp-6iv3.onrender.com>（买家客服前台） · <https://pawhelp-6iv3.onrender.com/rag-eval>（检索评测与只读后台）。部署在免费实例上，闲置 15 分钟会自动休眠，首次打开若遇冷启动唤醒约需等待 40～50 秒；每个浏览器会自动分配独立的访客 ID 与演示订单，互不干扰。

做这个项目时主要关心三件事：

- 知识库里找不到依据的问题直接拒答，同时给出转人工和建工单的入口，不让模型自己编政策。
- 建工单这类会写数据的操作，先给用户看一张确认卡，点了确认才写入。用户有多笔订单时，先让他选是哪一笔。
- 用一套 500 题的测试集衡量检索和回答效果，换了检索方案能直接看到指标变化。

演示数据是虚构的：16 份售后和商品文档、4 笔订单。换成自己的文档和订单接口后，检索、对话流程和两道检查都能照常运行（接入方式见 [业务数据接入](docs/data-integration.md)）。但下文的评测结果和阈值都是在这份演示数据上得到的，换了数据要重新出题、标注和校准，不能直接沿用。

## 界面

![多笔订单先选单，查完物流后，提交工单前弹出确认卡](docs/images/interrupt-flow.png)

<table width="100%">
  <tr><th width="50%">知识问答与超纲拒答</th><th width="50%">检索与生成评测</th></tr>
  <tr><td width="50%" valign="top"><img src="docs/images/chat.png" width="100%" alt="知识问答与超纲拒答"></td><td width="50%" valign="top"><img src="docs/images/rag-eval.png" width="100%" alt="检索与生成评测"></td></tr>
  <tr><th width="50%">知识库管理</th><th width="50%">待答问题审核</th></tr>
  <tr><td width="50%" valign="top"><img src="docs/images/kb.png" width="100%" alt="知识库管理"></td><td width="50%" valign="top"><img src="docs/images/review.png" width="100%" alt="待答问题审核"></td></tr>
</table>

## 功能

- 知识问答：向量检索和 BM25 混合召回，再用 BGE 重排。回答里带引用编号，点开能看到原文。
- 订单与售后：查订单、查物流、申请退款、登记工单。物流和售后服务通过 MCP 接入。
- 多轮对话：支持多会话切换和流式输出。长对话会分段做摘要，追问时还记得前面提过的订单和商品。
- 知识库后台：同步 Markdown 文档、手动录入问答、从历史对话里提取常见问题。线上没答上来的问题会汇总到审核页，人工补好答案、确认和已有内容不冲突后再入库。
- 统计：按意图统计 Token 用量和费用；未答问题按 17 个主题归类，方便判断先补哪部分知识。

## 处理流程

```mermaid
flowchart LR
    Q["买家提问"] --> R{"意图识别"}
    R -->|"商品 / 售后规则"| KB["混合检索 + 重排"]
    KB --> G1{"资料是否相关"}
    G1 -->|"不相关"| REF["拒答，提供转人工 / 建工单"]
    G1 -->|"相关"| G2{"资料够不够回答"}
    G2 -->|"不够"| REF
    G2 -->|"够"| ANS["生成回答，附引用编号"]
    R -->|"查订单 / 物流 / 售后"| ORD["选订单 → 查单和物流 → 确认工单"]
    REF -.->|"未答问题"| REV["后台补充答案后入库"]
    REV -.-> KB
```

知识类问题在生成回答前要过两道检查：

1. 检索结果和问题是否相关。根据检索得分算一个分数，低于阈值（本地模型 `0.174`，托管 API 后端 `0.221`，均用人工复核样本校准）就拒答。阈值与知识文档及后端类型绑定：文档或后端一改，未校准组合就自动停用并退回旧规则告警。重新校准用 `scripts/calibrate_evidence.py`，需要至少 30 条标注。
2. 检索到的内容够不够回答。比如有人问“饮水机保修多久”，文档里只写了“电子类商品保修 12 个月”，就得判断饮水机算不算电子类。这一步可以交给大模型，也可以用 Jev：Jev 给出的概率不低于 0.60 就回答，不高于 0.05 就拒答；介于两者之间，或者 Jev 调用失败，再交给大模型判断。在 403 道评测题上，92% 由 Jev 直接给出结论；77 道独立验证题没有出现误放或误拒。

我也试过用 Jev 复核意图识别，效果和原来的做法一样，所以没有接入。两组实验的数据见 [ADR 0003](docs/adr/0003-calibrated-evidence-gate-and-jev-routing.md)。启用 Jev 需要设置 `EVIDENCE_JUDGE=jev` 和 `TYPESAFE_API_KEY`，默认用大模型。

## 检索评测

用 16 份文档（切成 97 个知识块）出了 500 道题：410 道能在文档里找到答案，90 道是文档没覆盖、应该拒答的问题。四种检索方式的结果如下：

| 检索方式 | Recall@5 | MRR | 口语提问 MRR | 多要点 Recall@5 | 故障码与型号 MRR |
|---|---:|---:|---:|---:|---:|
| 向量检索 `dense` | 0.980 | 0.859 | 0.903 | 0.947 | 0.897 |
| 关键词 `bm25` | 0.976 | 0.842 | 0.842 | 0.947 | **0.930** |
| 混合召回 `hybrid` | 0.983 | 0.866 | 0.905 | 0.952 | 0.906 |
| 混合召回 + 重排 | **0.997** | **0.900** | **0.956** | **0.992** | 0.904 |

整体上混合召回加重排最好，口语化的提问提升最明显。故障码和型号这类需要精确匹配的问题，单用 BM25 反而更好。90 道超纲题全部拒答。测试集怎么构造的、每次实验的完整记录，见 [evals/README.md](evals/README.md) 和 [reports/retrieval-evaluation.md](reports/retrieval-evaluation.md)。

## 本地运行

需要 Python 3.12、[uv](https://docs.astral.sh/uv/) 和 Docker。第一次启动会下载约 3.3 GB 的检索和重排模型，国内网络可以设置 `HF_ENDPOINT=https://hf-mirror.com`。如果本机给 uv 配过镜像（`UV_INDEX_URL` 等），先清掉，否则 `--locked` 会和锁文件冲突。

```bash
uv sync --locked
cp .env.example .env            # Windows PowerShell 用 Copy-Item；填入模型的 API Key
uv run --locked pawhelp-start --bootstrap

# 也可以分步执行：
docker compose up -d --wait mysql etcd minio milvus && uv run --locked alembic upgrade head
uv run --locked python -m scripts.ingest_knowledge && uv run --locked python -m scripts.vectorize_knowledge
uv run --locked python -m scripts.start
```

启动后，<http://127.0.0.1:8000/> 是客服页面，<http://127.0.0.1:8000/rag-eval> 进入后台。`uv run pytest` 使用假模型，不需要 API Key。更多运行细节和公开部署时要改的配置，见 [docs/operations.md](docs/operations.md)。

| 页面 | 路径 | 内容 |
|---|---|---|
| 客服前台 | `/` | 对话、选订单、确认工单、查看引用原文 |
| 知识库 | `/kb` | 同步文档、录入问答、更新索引、调试检索 |
| 待答问题审核 | `/review` | 合并重复提问、补充答案、发布入库 |
| 主题分布 | `/topics` | 未答问题的 17 类主题统计 |
| 检索评测 | `/rag-eval` | 四种检索方式对比、回答质量、错题筛选 |
| 用量与成本 | `/observability` | 按意图统计 Token 和费用、评测趋势 |
| 分类模型 | `/acceptance` | 主题分类模型的测试结果和样本复核 |

## 目录

```text
app/
  workflow/     对话流程：意图识别、选订单、工单确认、多轮记忆
  knowledge/    文档切分、向量化、混合检索、重排、入库冲突检查
  tools/        订单、物流、售后工具的注册和调用
  api/          HTTP / SSE 接口和后台鉴权
  topics/       未答问题的主题分类
mcp_servers/    物流和售后的 MCP 演示服务
docs/adr/       设计决策记录
evals/          检索、意图识别和知识冲突的测试集
tests/          单元测试、浏览器检查和 MySQL 集成测试
```

## 文档

- 设计：[CONTEXT.md](CONTEXT.md) · [模块说明](docs/project-structure.md) · [ADR 0001 MySQL 与 Milvus 的数据同步](docs/adr/0001-mysql-authority-and-milvus-derived-index.md) · [ADR 0002 对话流程与两次确认](docs/adr/0002-deterministic-graph-and-two-stage-interrupts.md) · [ADR 0003 回答前的证据检查](docs/adr/0003-calibrated-evidence-gate-and-jev-routing.md) · [ADR 0004 多轮对话记忆](docs/adr/0004-immutable-three-layer-session-memory.md)
- 其他：[评测说明](evals/README.md) · [运行与部署](docs/operations.md) · [业务数据接入](docs/data-integration.md) · [分类模型](docs/topic-classifier.md) · [贡献指南](CONTRIBUTING.md) · [安全说明](SECURITY.md) · [更新日志](CHANGELOG.md) · [MIT License](LICENSE)

## English Overview

PawHelp is a customer-support agent for a fictional pet-supplies store, built with FastAPI, LangGraph, MySQL 8.4 and Milvus 2.6. It answers policy and product questions with cited sources and declines when the knowledge base has nothing to support an answer. It also looks up orders and shipping, and asks the user to confirm before creating a ticket. A 500-question test set, 90 of them out of scope, is used to compare retrieval strategies. Live demo: <https://pawhelp-6iv3.onrender.com> (hosted on a free tier that sleeps after 15 minutes of inactivity; the first load may take ~45 seconds to wake up). Most documentation is in Chinese.

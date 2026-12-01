# PawHelp 运行说明

所有命令从仓库根目录执行。Python 3.12；依赖由 `pyproject.toml` 和 `uv.lock` 统一管理。不另建第二个 Python 项目。

## 一键启动

```powershell
# 首次运行推荐加 --bootstrap 自动完成 Markdown 知识导入与 Milvus 向量化
uv run --locked pawhelp-start --bootstrap
# 等价命令：uv run --locked python -m scripts.start --bootstrap
```

依次：`docker compose up -d --wait`（MySQL、etcd、MinIO、Milvus）→ `alembic upgrade head` →（`--bootstrap` 且知识库尚未导入时自动串联 `scripts.ingest_knowledge` 与 `scripts.vectorize_knowledge`）→ 物流 MCP（默认 8101，自动从 `MCP_LOGISTICS_URL` 解析端口并注入 `MCP_LOGISTICS_PORT`）、售后 MCP（默认 8102，自动注入 `MCP_AFTERSALES_PORT`）、主题分类器（8110，未训练出 `data/topic-classifier/model` 时跳过）、主应用（8000）。子进程直接用当前虚拟环境的 Python 启动，日志写入 `.runtime/logs/<服务>.log`；某个服务意外退出时打印其日志末尾并停止其余服务。端口已被占用时沿用正在运行的服务。Ctrl+C 停止本脚本启动的进程，容器继续运行（需要时 `docker compose stop`）。`--no-docker`、`--no-mcp`、`--no-classifier` 跳过对应部分。

主应用启动后在后台加载并预热 BGE-M3 与重排模型（首次运行会下载约 **3.3 GB** BGE 权重，国内网络可配置 `HF_ENDPOINT=https://hf-mirror.com` 或 `HTTPS_PROXY`），页面先可用；`GET /health` 的 `knowledge_models` 为 `loading`、`ready` 或 `failed`。预热完成前到达的提问会等待加载完成，不会重复加载。

## 安装、迁移和主应用（分步）

```powershell
uv sync --locked --all-extras
# 仅首次：已有 .env 不要覆盖（Linux/macOS 用 cp .env.example .env）
Copy-Item .env.example .env
docker compose up -d --wait mysql etcd minio milvus
uv run --locked alembic upgrade head
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

已安装环境可以直接使用 `./.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`（Linux/macOS 为 `./.venv/bin/python -m uvicorn ...`）。所有后台包括 `/topics` 和 `/acceptance` 都在 8000。

`uv.lock` 只记录 `pypi.org` 和 `download.pytorch.org` 的下载地址（Windows/Linux 安装 `cu130` 版 `torch`，macOS 自动使用 PyPI 官方 wheel），本地和 CI 共用这一份，不要在 `pyproject.toml` 里加镜像 index。uv 按锁文件里的地址安装，`UV_DEFAULT_INDEX`、`UV_INDEX_URL` 或用户级 `uv.toml` 里配置的镜像（如清华源）不会加速 `uv sync`，反而会让 `--locked` 报锁文件需要更新（uv 0.11.18 实测）。在本仓库执行 uv 命令前先清掉这些变量；国内网络慢时用 `HTTPS_PROXY` 走代理。`uv lock` 同样要在没有镜像变量的环境里运行，否则锁文件会被改写成镜像地址：

```powershell
Remove-Item Env:UV_DEFAULT_INDEX, Env:UV_INDEX_URL -ErrorAction SilentlyContinue
uv sync --locked --all-extras
```

`CHAT_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY` 配置上游模型；`.env.example` 默认显式设置 `MODEL_CONTEXT_WINDOW=65536` 与 `MODEL_MAX_OUTPUT_TOKENS=1024`，上下文高级预算参数以注释分组附于 `.env.example` 末尾。`DATABASE_URL` 是数据库凭据，只留在本地 `.env`。`STRUCTURED_OUTPUT_METHOD` 必须由上游支持。示例数据库默认 Docker 3307，不是系统 MySQL 的默认 3306。

新安装默认业务库与账号均为 `pawhelp`。已有数据库只执行 Alembic 升级（`DATABASE_URL` 已与 LLM 密钥解耦，无 `OPENAI_API_KEY` 也可独立执行迁移），不执行 DROP 或重新 seed。演示订单与知识库初始化命令均为显式离线操作：

```powershell
uv run python -m scripts.seed_demo_orders
uv run python -m scripts.ingest_knowledge
uv run python -m scripts.vectorize_knowledge
```

固定演示订单不是实时交易；日期自然变旧，不应每天重置已有订单。

客户入口为 `/`，管理入口为 `/admin`。当前无登录、注册或角色权限，两个入口的分离仅用于区分客户和运营任务。浏览器首次打开迁移后的聊天页时，会先按本机 `.runtime/client-storage-migration.json` 迁移原 UUID、会话和反馈值，再初始化聊天；本地留有恢复副本。同源新旧身份冲突时停止初始化，不自动合并或生成新身份。`localhost`、`127.0.0.1` 和不同浏览器配置文件各自独立，须在原来源打开才能迁移；所有使用中的配置文件确认后，可归档本机策略文件，新的安装不需要该文件。更多安全限制见根目录 `SECURITY.md`。

## MCP 工具（可选）

`scripts.start` 已包含这两个服务，并自动将 `MCP_LOGISTICS_URL` / `MCP_AFTERSALES_URL` 中的端口透传至子进程 `MCP_LOGISTICS_PORT` / `MCP_AFTERSALES_PORT`；单独启动时分别在两个终端运行：

```powershell
uv run python -m mcp_servers.logistics_server
uv run python -m mcp_servers.aftersales_server
```

默认 8101、8102，对应 `.env.example` 的 MCP URL。它们和主服务使用同一个本地演示 secret；上线须替换可信身份与认证。无需 MCP 时在 `.env` 设置 `MCP_ENABLED=false`，重启主应用，不要删掉插件代码。

## Langfuse（可选）

参考 `.env.langfuse.example`，复制为本地 `.env.langfuse` 并配置，然后：

```powershell
docker compose --env-file .env.langfuse -f compose.langfuse.yaml up -d
```

在主应用 `.env` 中配置本地 Langfuse 地址与凭据，并设置 `LANGFUSE_ENABLED=true`。默认不连接云端。token 用量缺失、失败和已知 0 区分显示；没有配置单价时不虚构费用。

## 飞轮与评测

`FLYWHEEL_INTERVAL_SECONDS=0`、`EVALUATION_INTERVAL_SECONDS=0` 默认关闭收费周期任务。页面上的运行操作需确认，不能为了看效果自动触发模型调用。

```powershell
uv run python -m scripts.run_retrieval_evals --retrieval-only --sample-per-bucket 1
uv run python -m scripts.search_knowledge "邮费怎么算"
uv run python -m scripts.show_context_budget
uv run python -m scripts.run_intent_evals --runs 3
```

上述检索不调用回答生成/裁判；意图评测每题调用 3 次意图识别模型。完整评测、会话挖掘（`scripts.mine_conversations`，强制经知识一致性门禁校验）、问题标准化与分类器预标会调用上游模型，费用/数据发送需另行授权。

## 验证与安全

```powershell
uv run pytest
uv run python -m scripts.check_sources
node scripts/check_frontend.cjs
```

`pytest` 使用脚本化的假模型和内存检查点，不调用付费模型、不读取本机 `.env`；MySQL 集成测试需要 `TEST_DATABASE_URL` 指向一个已迁移到最新版本的一次性数据库，否则跳过，不要指向业务库 `pawhelp`。后两条只检查源码与配置。GitHub Actions CI 挂载 `mysql:8.4` 服务容器执行数据库迁移并运行完整 `pytest`（含全部 MySQL 集成测试）及后两项静态检查。

本机后台控制不是公网认证。服务绑定回环地址，不把 8000/8110 直接暴露互联网。凭据与私人数据不上传 GitHub；先检查历史记录再发布。

## 公开部署注意事项

对外开放完整版服务时，在 `.env` 或部署平台的 Secrets 中设置以下配置。密钥只放在这两处，不要提交到仓库。

- **大模型**：`CHAT_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`、`OPENAI_MODEL=gemini-3.8-flash`、`OPENAI_API_KEY=<Google AI Studio Key>`。检测到 Gemini 接口时，结构化输出会自动改用 `function_calling`。国内网络在本机调试时需配置 `HTTPS_PROXY`。
- **无 GPU 环境的检索模型托管（推荐）**：设置 `RETRIEVAL_BACKEND=api`、`RETRIEVAL_API_BASE_URL=https://api.siliconflow.cn/v1`（海外机房可用 `https://api.siliconflow.com/v1`，需与密钥所属站点一致）及 `RETRIEVAL_API_KEY`。启用后自动加载独立校准文件 `config/evidence-calibration.api.json`（阈值 `0.221`），`Dockerfile` 默认按该轻量模式构建，无需安装 PyTorch 与 3.3 GB 本地权重。
- **云端数据库**：支持直接粘贴 TiDB Cloud Serverless 连接串（代码会自动将 `mysql://` 升级为 `mysql+asyncmy://`，并为 `.tidbcloud.com` 自动开启 `certifi` TLS 证书校验）；Zilliz Cloud 托管 Milvus 同时设置 `MILVUS_URI` 与 `MILVUS_TOKEN`。
- **证据核验**：`EVIDENCE_JUDGE=jev` 与 `TYPESAFE_API_KEY`。Jev 超时、报错或校准不匹配时自动交回大模型判断。访客的问题会发送给 TypeSafe。
- **防刷**：`CHAT_RATE_LIMIT_PER_MINUTE=5`、`CHAT_RATE_LIMIT_PER_DAY=25`、`CHAT_GLOBAL_DAILY_LIMIT=200`。计数保存在进程内存中，服务重启后清零，只是第一道防线；真正的费用上限要在 Google Cloud 控制台为 Generative Language API 设置每日请求配额。服务部署在反向代理之后时设置 `CHAT_TRUST_PROXY_HEADERS=true`，否则所有访客会被当成同一个 IP；开启后只采信代理追加在 `X-Forwarded-For` 最右侧的地址。
- **免费免绑卡托管（Render Blueprint）**：仓库内置 `render.yaml` 与去除本地大模型依赖的 `requirements-deploy.txt`（全栈运行内存实测约 371 MiB，低于 Render 免费版 512 MB 上限）。在 Render 控制台选择 **Blueprint** 关联 GitHub 仓库，按提示填入密钥即可零成本启动完整版（闲置 15 分钟自动休眠，首次访问唤醒约需 40～60 秒）。
- **Docker Compose 全栈一键部署（云服务器自托管或免 Python 环境体验）**：`compose.yaml` 内置 `full` profile 应用服务（`app`）。配好 `.env` 中的对话模型密钥与 `RETRIEVAL_API_KEY` 后执行 `docker compose --profile full up -d --build --wait`，容器内网自动对接 `mysql:3306` 与 `http://milvus:19530` 并拉起双 MCP 与主应用（默认绑定 `127.0.0.1:8000`，可通过 `APP_BIND_HOST` / `APP_PORT` 调整；未设置 `ADMIN_TOKEN` 时容器默认使用 `pawhelp-local-docker` 作为后台管理凭证）。若需将本地 CPU 版 BGE 模型打包进镜像，可使用 `LOCAL_BGE_MODELS=1 CONTAINER_RETRIEVAL_BACKEND=local docker compose --profile full up -d --build --wait`。

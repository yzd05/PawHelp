---
name: verify-pawhelp
description: "Launch, doctor, drive, and verify PawHelp's live customer-support web UI, Streamable HTTP MCP services, and operator consoles end-to-end as a real user, capturing browser and database evidence. Reach for this skill whenever UI, workflow, retrieval, tool-calling, order/refund/ticket state, or console authorization changes need live behavioral proof."
---

# Verify PawHelp

PawHelp is a FastAPI + LangGraph + MySQL + Milvus e-commerce customer-service web application with two companion Streamable HTTP MCP servers (`logistics` and `aftersales`), a browser chat client (`/`), and six operator consoles (`/kb`, `/review`, `/topics`, `/rag-eval`, `/observability`, `/acceptance`).

Read [`features/README.md`](./features/README.md) first to choose the matching feature recipe before driving the app.

## Launch

Start an isolated verification stack on dedicated ports (`18000` app, `18101` logistics MCP, `18102` aftersales MCP) so you never collide with a developer's `8000`/`8101`/`8102` session:

```powershell
$RUN_ID = "v1"
.\.venv\Scripts\python.exe .agents/skills/verify-pawhelp/scripts/control_pawhelp.py launch --run-id $RUN_ID --public-demo-readonly --admin-token pawhelp-verify-admin
```

(In agent sandboxes that terminate child processes when a foreground command exits, pass `--hold` on `launch` and run it as a background daemon; it prints the ready JSON once warm and exits automatically when `cleanup` removes `state.json`.)

What `launch` does and how readiness is defined:
1. Ensures Docker is running (auto-starts `$env:LOCALAPPDATA\Programs\DockerDesktop\Docker Desktop.exe` on Windows if needed) and brings up `mysql`, `etcd`, `minio`, and `milvus` via `docker compose up -d --wait`.
2. Runs `alembic upgrade head` and `scripts.start:bootstrap_knowledge` so all 16 Markdown documents (97 chunks) are ingested and vectorized into Milvus before serving traffic.
3. Refuses to start if `18000`, `18101`, or `18102` is already occupied.
4. Spawns `mcp_servers.logistics_server`, `mcp_servers.aftersales_server`, and `uvicorn app.main:app`, recording exact child PIDs in `.runtime/verify/$RUN_ID/state.json`.
5. Blocks until both MCP TCP ports accept connections **and** `GET http://127.0.0.1:18000/health` returns `{"status": "ok", "knowledge_models": "ready"}` (usable, not merely listening while BGE models warm up).

## Doctor

Run `doctor` before driving (and first whenever anything looks wrong):

```powershell
.\.venv\Scripts\python.exe .agents/skills/verify-pawhelp/scripts/control_pawhelp.py doctor --run-id $RUN_ID
```

`doctor` exits `0` only when:
- `.runtime/verify/$RUN_ID/state.json` exists and all three spawned PIDs (`logistics`, `aftersales`, `app`) are alive;
- Both MCP ports (`18101`, `18102`) are open;
- `/health` reports `status == "ok"` and `knowledge_models == "ready"`;
- `/openapi.json` confirms `info.title == "PawHelp"`;
- MySQL contains `>= 90` vectorized `knowledge_chunks`;
- Local Chrome/Chromium/Edge headless binary is detected via `browser_ctl.cjs check-bin`.

## Drive

Drive the browser UI through the skill's zero-dependency CDP controller `browser_ctl.cjs` (`--run-id $RUN_ID`, with isolated `--user-data-dir` per `--profile`) so each verification run starts with a clean `localStorage` (`pawhelp.userId` UUID auto-generated on first load, seeding 4 isolated demo orders `#1001`–`#1004` in MySQL) without Windows daemon pipe hangs:

```powershell
node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs open --run-id $RUN_ID --url http://127.0.0.1:18000/
node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs fill --run-id $RUN_ID --selector "#messageInput" --value "帮我查询一下我的订单和最新物流进度"
node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs click --run-id $RUN_ID --selector "#sendButton"
node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs wait-idle --run-id $RUN_ID
```

Stable UI handles in this repo:
- **Customer Chat (`/`)**:
  - New session button: `#newChatButton` (`+ 新建会话`)
  - Composer input & send button: `#messageInput` (`aria-label` / placeholder), `#sendButton` (`发送`)
  - Left sidebar recent orders: `#sidebarOrderList .sidebar-order-item` (`#1002` 已发货, `#1001` 已签收 2d, `#1004` 已签收 10d, `#1003` 待付款)
  - Left sidebar session history: `#conversationList .session-button`
  - Welcome quick-prompt stickers: `#suggestions .suggestion`
  - Assistant reply rows & tool badges: `.message-row.assistant`, `.tool-badge.succeeded` (`✓ 已核对订单信息`, `✓ 已同步实时物流`, `✓ 已登记专属工单`)
  - Inline citation buttons & modal: `.citation-ref` (`[1]`), `#sourceModal`, `#sourceMeta`, `#sourceClose` (`关闭`)
  - Feedback buttons: `.feedback-button[aria-label="解答有帮助"]` (`👍`), `.feedback-button[aria-label="解答没有帮助"]` (`👎`)
  - Order picker interrupt cards: `.order-choice` (`选择此订单 →`)
  - Ticket confirmation receipt interrupt: `[data-ticket-preview]`, `.ticket-confirm-btn.secondary` (`取消`), `.ticket-confirm-btn.primary` (`确认提交工单`)
  - Suggested action buttons & modals: `.suggested-action` (`申请退款` → `#refundModal` / `#refundReason` / `#refundSubmit`; `建工单` → `#ticketModal` / `#ticketType` / `#ticketDescription` / `#ticketSubmit`; `转人工`)
- **Operator Consoles**:
  - Global console sidebar: `aside.console-sidebar` (`知识库` `/kb`, `知识审核` `/review`, `主题分布` `/topics`, `检索评测` `/rag-eval`, `用量与成本` `/observability`, `分类模型` `/acceptance`)
  - Operator credential trigger & dialog: `.console-token-button` (`设置访问凭证` / `已配置访问凭证`), `dialog.console-token-dialog`

Read back the active browser visitor UUID for database side-effect verification:

```powershell
$USER_ID = (node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs eval --run-id $RUN_ID --expr "localStorage.getItem('pawhelp.userId')").Trim('"')
```

## Evidence

Store all proof artifacts in `.scratch/verification/$RUN_ID/` (gitignored, preserved across `cleanup`).

Proof standards:
1. **Real user path only**: Drive `/` and console pages through `browser_ctl.cjs` interactions (`open`, `click`, `fill`, `select`, `wait-idle`), never by POSTing directly to `/v1/chat/stream` or mutating SQL tables behind the UI's back.
2. **Action + resulting state**: After streaming replies, run `wait-idle`, then capture both an accessibility tree snapshot (`.aria.txt`) and a visual PNG screenshot (`.png`) in one command:
   ```powershell
   node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs proof --run-id $RUN_ID --name <step-name>
   ```
3. **Second-view DB side-effect proof**: For any state-changing flow (seeded orders, conversation creation, 👍/👎 feedback, `申请退款` submission, `确认提交工单` / `取消`), capture persisted MySQL rows with:

```powershell
.\.venv\Scripts\python.exe .agents/skills/verify-pawhelp/scripts/control_pawhelp.py db-proof --run-id $RUN_ID --user-id $USER_ID --out ".scratch/verification/$RUN_ID/db-proof.json"
```

## Cleanup

Always tear down what the run started — even after a failed iteration — and confirm proof files remain in `.scratch/verification/$RUN_ID/`:

```powershell
.\.venv\Scripts\python.exe .agents/skills/verify-pawhelp/scripts/control_pawhelp.py cleanup --run-id $RUN_ID --purge-user-id $USER_ID
Get-ChildItem ".scratch/verification/$RUN_ID"
```

Safety invariants of `cleanup`:
- Terminates **only** the exact process trees recorded in `.runtime/verify/$RUN_ID/state.json` and `.runtime/verify/$RUN_ID/browser-*.json` (never kills arbitrary `python.exe`, `chrome.exe`, or shared Docker containers).
- Purges only the disposable `--purge-user-id` visitor's rows in MySQL (`orders`, `shipments`, `conversations`, `messages`, `tickets`, `refund_requests`), leaving curated knowledge chunks and baseline data untouched.
- Removes `.runtime/verify/$RUN_ID/` scratch logs/PIDs while **preserving** `.scratch/verification/$RUN_ID/` evidence files.

## Helpers

`control_pawhelp.py` and `browser_ctl.cjs` (`.agents/skills/verify-pawhelp/scripts/`) are the standalone lifecycle, CDP browser, and DB-proof helpers:

```powershell
.\.venv\Scripts\python.exe .agents/skills/verify-pawhelp/scripts/control_pawhelp.py launch --run-id <id> [--port 18000] [--logistics-port 18101] [--aftersales-port 18102] [--public-demo-readonly] [--admin-token <token>] [--hold]
.\.venv\Scripts\python.exe .agents/skills/verify-pawhelp/scripts/control_pawhelp.py doctor --run-id <id>
node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs <open|click|fill|select|wait-idle|eval|proof|close> --run-id <id> [--profile default|remote] ...
.\.venv\Scripts\python.exe .agents/skills/verify-pawhelp/scripts/control_pawhelp.py db-proof --run-id <id> --user-id <uuid> [--out <path>]
.\.venv\Scripts\python.exe .agents/skills/verify-pawhelp/scripts/control_pawhelp.py cleanup --run-id <id> [--purge-user-id <uuid>]
```

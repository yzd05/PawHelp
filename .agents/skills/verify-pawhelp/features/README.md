# PawHelp verification map

This directory is the maintained source for verifying the user-facing behavior of PawHelp. Read this index before driving the application, then follow the matching feature file as the exact verification recipe.

## Baseline preconditions

- Launch an isolated PawHelp stack at `http://127.0.0.1:18000` (with Logistics MCP at `18101` and Aftersales MCP at `18102`) using `.\.venv\Scripts\python.exe .agents/skills/verify-pawhelp/scripts/control_pawhelp.py launch --run-id $RUN_ID --public-demo-readonly --admin-token pawhelp-verify-admin`.
- Run `.\.venv\Scripts\python.exe .agents/skills/verify-pawhelp/scripts/control_pawhelp.py doctor --run-id $RUN_ID` and require `healthy: true` (`knowledge_models: "ready"`, `ready_knowledge_chunks >= 90`).
- Use the isolated CDP browser controller `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs ... --run-id $RUN_ID` so `localStorage["pawhelp.userId"]` starts fresh and seeds the 4 per-visitor demo orders (`#1001` delivered 2d ago, `#1002` shipped in transit, `#1003` pending payment, `#1004` delivered 10d ago).
- Never drive an instance on port `8000` that was not started by this verification run.

## Driving conventions

- Start every recipe from `http://127.0.0.1:18000/` (clicking `+ 新建会话` when starting a clean chat journey) unless its preconditions specify a console route.
- Prefer semantic selectors, accessible button labels, and `browser_ctl.cjs` commands (`open`, `click`, `fill`, `select`, `wait-idle`, `proof`) over brittle DOM coordinates. Note: on Windows PowerShell/Python `subprocess`, `agent-browser`'s background daemon inherits stdout pipes and blocks `open`; always use `browser_ctl.cjs` (`detached: true`, `.unref()`).
- Wait for SSE streaming to finish (`#agentStatus` text returns to `"宠物智能生活馆 · 7×24 小时在线服务"`) before asserting reply content or clicking follow-up controls.
- Store all proof artifacts under `.scratch/verification/$RUN_ID/` and never delete proof artifacts during `cleanup`.

## Proof and skip reporting

- Capture both the user action and the resulting state, not only the final screen.
- UI proof requires both an ARIA snapshot (`.aria.txt`) and a PNG screenshot (`.png`) with the PawHelp header/brand visible.
- Mutation proof (feedback votes, refund submissions, ticket creation/cancellation) requires running `control_pawhelp.py db-proof` as a second independent read of MySQL state.
- Record the feature ID and entry point used with every artifact.
- Report any unreachable path with the exact attempted command and unmet precondition; never claim a skipped entry point was verified via another path.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior, followed by four H2 sections in exact order:

1. `Sub-features` lists short IDs with one line per behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with browser_ctl and control_pawhelp` starts with `Preconditions:` and pairs each user action with an exact command and observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

## Features

- [Order lookup and live logistics](./order-and-logistics.md) covers sidebar order shortcuts, multi-order interrupt selection cards, MCP logistics traces in Beijing time, unpaid order lookup, and session history recall.
- [Order-bound returns and refunds](./returns-and-refunds.md) covers 7-day eligible returns with refund form submission (`#1001`), in-transit shipped order return guidance (`#1002`), expired >7-day return window checks (`#1004`), and unpaid order cancellation guidance (`#1003`).
- [Grounded RAG knowledge, citations, and calibrated refusal](./knowledge-and-refusal.md) covers policy/troubleshooting Q&A, inline `[n]` citation modal inspection, thumbs-up/down feedback persistence, and honest out-of-scope refusal.
- [Secondary ticket confirmation and human escalation](./ticket-confirmation.md) covers natural-language ticket creation with pre-write receipt confirmation, cancel vs confirm DB invariants, and fallback `建工单` modal submission.
- [Operator consoles and public demo privacy guards](./operator-consoles.md) covers `/kb`, `/rag-eval`, `/observability`, `/acceptance`, and `/review` + `/topics` read-only privacy enforcement and `ADMIN_TOKEN` unlock.

# Operator consoles and public demo privacy guards

Operator consoles and public demo privacy guards expose read-only engineering dashboards (`/kb`, `/rag-eval`, `/observability`, `/topics`, `/acceptance`) while hiding visitor raw question text (`/review`, `/topics/questions`) and blocking mutating endpoints (`403`) until an operator supplies `ADMIN_TOKEN` via `设置访问凭证`.

## Sub-features

- `console-kb-and-rageval` renders the 16-document / 97-chunk knowledge inventory (`/kb`) and 500-case 4-strategy retrieval evaluation benchmark (`/rag-eval`).
- `console-observability` renders intent token usage, EvidenceGate calibration curves, and hides `#langfuse` (`打开 Langfuse ↗`) completely when `LANGFUSE_ENABLED=false`.
- `console-topic-acceptance` renders offline batch classifier status (`离线批处理`), Micro F1 `0.9527`, and the 17-class F1 breakdown (`/acceptance` & `/acceptance/eval`).
- `console-privacy-and-token` hides visitor raw questions on `/review` for unauthenticated public demo visitors (`PUBLIC_DEMO_READONLY=true`), blocks unauthenticated mutations (`403`), and unlocks full review queue access when `ADMIN_TOKEN` is saved in `设置访问凭证`.

## How to get to it (user POV)

- Click `检索评测与运营后台 ↗` from `/` or navigate directly to `/kb`, `/rag-eval`, `/observability`, `/topics`, `/acceptance`, and `/review`.
- Click `设置访问凭证` at the bottom of `aside.console-sidebar` to enter or clear `ADMIN_TOKEN`.

## Driving it with browser_ctl and control_pawhelp

Preconditions:

- Stack was launched with `--public-demo-readonly --admin-token pawhelp-verify-admin`.
- Note on loopback vs remote behavior: `app/api/auth.py` grants automatic local-admin access to verified `127.0.0.1` / `localhost` loopback requests carrying `X-PawHelp-Local-Admin: 1`. To test remote public-visitor behavior locally, pass `--extra-header X-Forwarded-For=203.0.113.10` with `--profile remote` in `browser_ctl.cjs`.

- **Verify `/kb` and `/rag-eval`.** Open `http://127.0.0.1:18000/kb` and `/rag-eval` with `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs open --run-id $RUN_ID --url ...`. Confirm `/kb` lists vectorized chunks across 16 documents, and `/rag-eval` renders the 500-case benchmark (`0.900` MRR on `混合 + Rerank`).
- **Verify `/observability` and hidden Langfuse button.** Open `http://127.0.0.1:18000/observability`. Run `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs eval --run-id $RUN_ID --expr "getComputedStyle(document.getElementById('langfuse')).display"`. Output is `"none"`, `#configuration` states `Langfuse 追踪：未启用（使用内置用量台账）`, and `#calibrationSummary` shows the active calibrated threshold.
- **Verify `/acceptance` and `/acceptance/eval`.** Open `http://127.0.0.1:18000/acceptance` and `/acceptance/eval`. Confirm `离线批处理`, Micro F1 `0.9527`, `核心与常规类目全部达标`, and all 17 topic rows render.
- **Verify remote public-visitor privacy guard & `ADMIN_TOKEN` unlock on `/review`.** Open a remote-simulated profile `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs open --run-id $RUN_ID --profile remote --extra-header X-Forwarded-For=203.0.113.10 --url http://127.0.0.1:18000/review`. Confirm `#list` shows the privacy protection notice (`公开演示模式默认隐藏真实待审提问原文`) instead of raw visitor questions. Then click `.console-token-button` (`设置访问凭证`), fill `pawhelp-verify-admin`, click `保存并刷新`, reopen `/review` with `--extra-header X-Forwarded-For=203.0.113.10`, and confirm `.console-token-button` changes to `已配置访问凭证` and `/review` loads the live queue (`工单队列已同步`). Close `--profile remote`.
- **Proof.** Capture `browser_ctl.cjs proof` snapshots and screenshots for `/observability`, `/acceptance/eval`, and `/review` (locked vs unlocked) under `.scratch/verification/$RUN_ID/`.

## Gotchas

- Localhost (`127.0.0.1`) requests without proxy headers intentionally bypass `ADMIN_TOKEN` via `local_page_request()`; always pass `X-Forwarded-For` when verifying public-demo read-only restrictions on a local machine.
- `ADMIN_TOKEN` is stored in `sessionStorage`, so opening a new tab or closing the session resets credentials back to public read-only mode.

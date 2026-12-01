# Grounded RAG knowledge, citations, and calibrated refusal

Grounded RAG knowledge, citations, and calibrated refusal answers store policy and smart-device troubleshooting questions strictly from vectorized knowledge chunks with clickable `[n]` source citations, records per-message helpfulness votes, and refuses out-of-scope questions honestly with human-handoff options.

## Sub-features

- `rag-grounded-answer` answers in-scope policy and device troubleshooting questions with inline `[n]` citation buttons.
- `rag-citation-modal` opens `#sourceModal` (`服务参考依据`) displaying deduplicated section metadata and verbatim chunk text when `[n]` is clicked, and closes cleanly via `关闭` or `Escape`.
- `rag-message-feedback` records a single `up` (`👍`) or `down` (`👎`) vote per assistant message and persists it to `messages.feedback`.
- `rag-calibrated-refusal` intercepts out-of-scope questions (`预约师傅上门给猫咪洗澡美容`) via the calibrated two-stage evidence gate and replies `抱歉，当前知识库没有足够证据回答这个问题，我不会猜测。` with `转人工` and `建工单`.

## How to get to it (user POV)

- Click welcome quick-prompt stickers `7 天无理由退货的运费规则` or `咨询未开通的上门洗护服务` on `/`.
- Type any product/manual/policy question (such as `家里买的宠物饮水机不出水了怎么排查？`) in `#messageInput`.
- Click `[1]` inside an assistant answer to inspect its source passage, or click `👍` / `👎` below the reply.

## Driving it with browser_ctl and control_pawhelp

Preconditions:

- `control_pawhelp.py doctor --run-id $RUN_ID` reports `healthy: true` and `ready_knowledge_chunks >= 90`.
- Browser session `pawhelp-$RUN_ID` is open at `http://127.0.0.1:18000/` on a clean conversation (`+ 新建会话`).

- **Ask grounded troubleshooting question.** Send `家里买的宠物饮水机不出水了怎么排查？` in `#messageInput` and wait for idle. The reply explains checking water level and cleaning the water pump, with at least one `.citation-ref` button (`[1]`).
- **Inspect citation modal.** Click `.citation-ref` (`[1]`). `#sourceModal` becomes visible (`hidden == false`), `#sourceMeta` displays `售后手册 / 常见故障自查` (without duplicated `售后手册 · 售后手册` prefix), and `#sourceAnswer` shows the verbatim chunk text. Click `#sourceClose` (`关闭`) and confirm `#sourceModal` is hidden again.
- **Submit thumbs-up feedback.** Click `.feedback-button[aria-label="解答有帮助"]` (`👍`) on that reply. Both feedback buttons disable, `👍` gains `.selected`, and `.feedback-label` displays `感谢您的认可`.
- **Trigger calibrated out-of-scope refusal.** Send `请问你们店支持预约师傅上门给猫咪洗澡美容吗？` and wait for idle. The reply equals `抱歉，当前知识库没有足够证据回答这个问题，我不会猜测。`, has zero `.citation-ref` buttons, and renders `.suggested-action` buttons `转人工` and `建工单`.
- **Proof.** Capture `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs proof --run-id $RUN_ID --name knowledge-and-refusal` and `control_pawhelp.py db-proof --run-id $RUN_ID --user-id $USER_ID --out .scratch/verification/$RUN_ID/knowledge-and-refusal.db.json` confirming `feedback == "up"` on the troubleshooting message and `suggested_actions == ["转人工", "建工单"]` on the refusal message.

## Gotchas

- While `#sourceModal` is open, `#chatPageMain` sets `inert = true`; always close `#sourceModal` before interacting with chat controls underneath.
- Feedback votes are one-shot per `message_id`; clicking `👍` or `👎` a second time is a no-op by design.

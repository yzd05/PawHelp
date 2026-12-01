# Secondary ticket confirmation and human escalation

Secondary ticket confirmation and human escalation pauses every chat-proposed `create_ticket` write behind an explicit confirmation receipt (`📋 服务工单确认小票`), blocks concurrent chat turns until resolved, writes zero rows on cancellation, persists an idempotent `TICKET-*` record on confirmation, and supports explicit ticket creation from fallback `建工单` buttons.

## Sub-features

- `ticket-receipt-interrupt` pauses chat-initiated ticket creation before database execution and displays `📋 服务工单确认小票` with the customer's verbatim problem description.
- `ticket-cancel-no-write` cancels a pending ticket receipt cleanly without inserting any `tickets` row.
- `ticket-confirm-persist` confirms a pending ticket receipt and persists exactly one `TICKET-*` row (`待处理`) in MySQL.
- `ticket-handoff-fallback` handles `转人工` demo notice and `#ticketModal` submission from a suggested `建工单` button.

## How to get to it (user POV)

- Click the welcome quick-prompt sticker `商品破损登记专属售后工单` on `/`.
- Type an explicit ticket request with problem details (such as `订单 1001 收到的猫爬架立柱有破损，请帮我登记一个售后工单处理`) in `#messageInput`.
- Click `取消` or `确认提交工单` on `📋 服务工单确认小票`, or click `转人工` / `建工单` below a refusal or complaint reply.

## Driving it with browser_ctl and control_pawhelp

Preconditions:

- `control_pawhelp.py doctor --run-id $RUN_ID` reports `healthy: true`.
- Browser session `pawhelp-$RUN_ID` is open at `http://127.0.0.1:18000/` on a clean conversation (`+ 新建会话`).

- **Trigger ticket confirmation receipt and test cancel.** Send `订单 1001 收到的猫爬架立柱有破损，请帮我登记一个售后工单处理` and wait for idle. `[data-ticket-preview]` (`📋 服务工单确认小票`) appears with `诉求详情` matching the user's problem text, and `db-proof` shows `tickets: []` (zero pre-confirm writes). Click `取消` (`.ticket-confirm-btn.secondary`) and wait for idle. The receipt collapses to `已取消本次工单登记。`, the assistant replies `好的，已取消本次工单提交`, and `db-proof` still shows `tickets: []`.
- **Trigger ticket confirmation receipt and confirm.** Send `订单 1001 猫爬架底座也有裂纹，请重新帮我登记一个售后工单` and wait for idle. When `📋 服务工单确认小票` appears, click `确认提交工单` (`.ticket-confirm-btn.primary`) and wait for idle. Badge `✓ 已登记专属工单` and reply `工单已创建：TICKET-...（待处理）` appear.
- **Proof.** Capture `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs proof --run-id $RUN_ID --name ticket-confirmation` and `control_pawhelp.py db-proof --run-id $RUN_ID --user-id $USER_ID --out .scratch/verification/$RUN_ID/ticket-confirmation.db.json` confirming exactly 1 persisted `TICKET-*` row matching the confirmed second request and 0 rows from the cancelled first request.

## Gotchas

- Bare ticket requests without a problem description (`帮我建个工单`) deliberately prompt the shopper for details first instead of inventing a description; provide concrete issue text to reach the confirmation receipt in one turn.
- While `[data-ticket-preview]` is pending, sending a new message in `#messageInput` is blocked client-side and server-side (`409 ticket_confirmation_pending`) until `确认提交工单` or `取消` is clicked.

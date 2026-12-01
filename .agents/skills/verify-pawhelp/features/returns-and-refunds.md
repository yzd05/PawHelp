# Order-bound returns and refunds

Order-bound returns and refunds evaluates return, cancellation, and refund requests against the shopper's verified order state (`delivered <=7d`, `shipped` in transit, `delivered >7d` expired, and `pending_payment` unpaid), cites matching store policy clauses, and submits explicit refund applications through a bound modal form.

## Sub-features

- `return-delivered-eligible` confirms 7-day return eligibility on `#1001` (signed 2 days ago), cites `[n]` policy clauses, renders `申请退款`, and persists a `REFUND-*` record via `#refundModal`.
- `return-shipped-intransit` grounds in-transit return requests on `#1002` (`已发货`) with refusal-refund / post-signing return rules instead of falsely refusing for missing evidence.
- `return-delivered-expired` checks `#1004` (signed 10 days ago) against the 7-day window and explains clearly that 7-day no-reason return has expired while citing `[n]`.
- `return-unpaid-cancel` identifies `#1003` (`待付款`) as unpaid/unshipped via `query_order` (`✓ 已核对订单信息`), explains direct cancellation in `我的订单`, and withholds the `申请退款` button.

## How to get to it (user POV)

- Type a return or cancellation request naming an order (`订单 1001 收到的猫爬架我不喜欢，想申请退货`, `订单 1004 的猫爬架还能 7 天无理由退货吗？`, `订单 1003 猫抓板我不买了，帮我取消或者退钱`) in `#messageInput`.
- Type an order-less or pronoun return request (`帮我退货`, `那这个我不想要了，帮我退货`) and either resolve from context or pick an order card (`#1002`).
- Click the `申请退款` suggested action button below an eligible assistant reply to open `#refundModal` and submit the refund form.

## Driving it with browser_ctl and control_pawhelp

Preconditions:

- `control_pawhelp.py doctor --run-id $RUN_ID` reports `healthy: true` at `http://127.0.0.1:18000`.
- Browser session `pawhelp-$RUN_ID` is open at `http://127.0.0.1:18000/` on a clean conversation (`+ 新建会话`).

- **In-transit order `#1002` return via order picker.** Send `帮我退货` in `#messageInput`. When the 4-order picker appears, click `演示订单 1002` (`宠物饮水机 · 已发货`) and wait for idle. The assistant shows `✓ 已核对订单信息`, explains shipped-order refusal/return handling with valid `[n]` citation buttons (never `抱歉，当前知识库没有足够证据回答这个问题`), and surfaces `申请退款`.
- **Eligible order `#1001` return + refund modal submission.** Send `订单 1001 收到的猫爬架我不喜欢，想申请退货` and wait for idle. Confirm `✓ 已核对订单信息`, `[n]` citation button, and `申请退款` button appear. Click `申请退款`: `#refundModal` opens with `#refundOrder` pre-filled as `订单 1001`. Select `七天无理由` in `#refundReason`, fill `#refundDescription` with `包装完好未拆封`, and click `#refundSubmit` (`提交退款申请`). Modal closes, `申请退款` disables, and a confirmation bubble `退款申请已提交：REFUND-...（待人工审核）` appears.
- **Expired >7-day order `#1004` check.** Send `订单 1004 的猫爬架还能 7 天无理由退货吗？` and wait for idle. Confirm `✓ 已核对订单信息` appears and the reply states that `#1004` has exceeded the 7-day no-reason return window with a `[n]` citation (no blanket KB refusal).
- **Unpaid order `#1003` cancel/refund check.** Send `订单 1003 猫抓板我不买了，帮我取消或者退钱` and wait for idle. Confirm `✓ 已核对订单信息` appears, the reply explains `#1003` is unpaid (`待付款`) and can be cancelled directly before payment/shipment, and no `申请退款` button is rendered on that reply.
- **Proof.** Capture `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs proof --run-id $RUN_ID --name returns-and-refunds`, and `control_pawhelp.py db-proof --run-id $RUN_ID --user-id $USER_ID --out .scratch/verification/$RUN_ID/returns-and-refunds.db.json` confirming `refund_requests` has 1 row with `order_id == "1001"` and `reason == "七天无理由"`.

## Gotchas

- `申请退款` is bound to `(conversation_id, message_id, order_id)`; submitting a second refund with a different reason against the same `message_id` returns `409`.
- Never ask for or expect the chatbot to ask for a refund reason in free text — by design, refund reasons are chosen inside `#refundModal`.
- If `EVIDENCE_JUDGE=jev` or `llm` rejects an order-bound policy turn, check `app/workflow/nodes.py:_order_policy_question` to ensure verified order state is attached cleanly without raw order IDs.

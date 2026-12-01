# Order lookup and live logistics

Order lookup and live logistics lets a shopper inspect their recent orders from the sidebar, resolve ambiguous order requests through an interactive receipt picker, view real-time MCP shipment traces formatted in Beijing time, check unshipped orders safely, and recall orders discussed earlier in the session.

## Sub-features

- `order-sidebar-seeded` displays all 4 per-visitor demo orders (`#1002`, `#1001`, `#1004`, `#1003`) in the left sidebar and launches a one-click inquiry.
- `order-picker-interrupt` pauses ambiguous order/logistics questions with a 4-order receipt card and resumes the suspended workflow upon card selection.
- `order-mcp-trace` executes `query_order` followed by MCP `query_logistics`, rendering Beijing-time (`香港/北京时间`) tracking milestones and dual tool badges.
- `order-session-recall` summarizes previously queried orders accurately in chronological order without fabricating new tool lookups.

## How to get to it (user POV)

- Click any order button under `我的近期订单` in the left sidebar on `/`.
- Click the welcome quick-prompt sticker `查询我的订单与物流进度` on `/`.
- Type an order/logistics question without an order number (such as `帮我查询一下我的订单和最新物流进度`) or with an explicit order number (`帮我查一下订单 1002 的物流`) in `#messageInput` and press `Enter` or click `发送`.
- Ask `帮我回顾一下刚才我们聊过哪几个订单` in an active multi-turn conversation.

## Driving it with browser_ctl and control_pawhelp

Preconditions:

- `control_pawhelp.py doctor --run-id $RUN_ID` reports `healthy: true` at `http://127.0.0.1:18000`.
- Browser session `pawhelp-$RUN_ID` is open at `http://127.0.0.1:18000/` on a fresh conversation (`+ 新建会话`).

- **Verify seeded sidebar orders.** Open `/` and inspect the sidebar. Run `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs open --run-id $RUN_ID --url http://127.0.0.1:18000/` and `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs eval --run-id $RUN_ID --expr "document.querySelectorAll('#sidebarOrderList .sidebar-order-item').length"`. Output is `4` (`#1002` 已发货, `#1001` 已签收, `#1004` 已签收, `#1003` 待付款).
- **Trigger multi-order picker interrupt.** Click the welcome sticker `查询我的订单与物流进度` (or fill `#messageInput` with `帮我查询一下我的订单和最新物流进度` and click `#sendButton`), then run `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs wait-idle --run-id $RUN_ID`. An assistant card appears containing 4 `.order-choice` buttons (`演示订单 1001` through `演示订单 1004`) with `选择此订单 →`.
- **Select shipped order `#1002` and verify MCP trace.** Click the `演示订单 1002` (`宠物饮水机`) `.order-choice` button (`--selector ".order-choice" --text "1002"`) and run `wait-idle`. A user bubble `已选择订单 1002` appears, followed by an assistant reply containing `DEMO` tracking number, `香港/北京时间` timestamps, and both badges `✓ 已核对订单信息` and `✓ 已同步实时物流`.
- **Verify sidebar session timestamp in local timezone.** Inspect `#conversationList .session-button small`. The session badge displays the current Asia/Hong_Kong `MM/DD HH:MM · 进行中` time (matching local wall-clock hour, not -8h UTC).
- **Verify session recall.** Fill `#messageInput` with `帮我回顾一下刚才我们查过哪个订单` and click `#sendButton`. Wait for idle. The assistant names `订单 1002` (`宠物饮水机`) from conversation history without emitting new `tool-badge` lookups.
- **Proof.** Capture `node .agents/skills/verify-pawhelp/scripts/browser_ctl.cjs proof --run-id $RUN_ID --name order-and-logistics` and `control_pawhelp.py db-proof --run-id $RUN_ID --user-id $USER_ID --out .scratch/verification/$RUN_ID/order-and-logistics.db.json` confirming `tool_names` contains `["query_order", "query_logistics"]`.

## Gotchas

- Clicking an `.order-choice` card disables all 4 buttons in that picker immediately; re-selecting another order requires sending a new turn.
- Order `#1003` (`待付款`) intentionally has `tracking_no: null`; querying its logistics must report that it has not shipped rather than inventing a tracking number.
- Wait for SSE completion (`#agentStatus` text equals `"宠物智能生活馆 · 7×24 小时在线服务"`) before snapshotting, or `.streaming-caret` partial text will be captured instead of final badges.

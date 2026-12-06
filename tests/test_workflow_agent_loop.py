from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest

from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.schemas import ChatRequest
from app.workflow.understanding import explicit_history_recall
from tests.workflow_fakes import InMemoryWorkflow, LabelledModel, LabelledSearch, checkpoint_state, open_workflow, run_example, run_script, run_turn, tool_call, tool_calls_chunk, turn, wf_settings

@pytest.mark.parametrize("intent,route", [("物流", "business"), ("订单", "business"), ("商品咨询", "knowledge"), ("退款退货", "order_knowledge"), ("售后", "order_knowledge"), ("投诉", "complaint"), ("闲聊", "smalltalk")])
async def test_seven_labelled_intents_use_the_required_four_routes(intent, route):
    outputs = ["有据可查。[1]"] if route in {"knowledge", "order_knowledge"} else ["您好"] if route == "business" else []
    question = f"{intent}订单1001" if route == "order_knowledge" else ("我要投诉" if intent == "投诉" else intent)
    service, model, search, events = await run_example(intent, question, outputs)
    assert events[-1].name == "done" and model.classifier_calls == 1 and len(search.calls) == (1 if route in {"knowledge", "order_knowledge"} else 0)
    assert model.agent_calls == (1 if route in {"business", "knowledge", "order_knowledge"} else 0) and ((not model.agent_calls) or "create_ticket" in model.tool_names)
    assert intent not in {"退款退货", "售后"} or "content_types" not in search.calls[0]
    assert intent != "投诉" or (events[-1].data["suggested_actions"] == ["转人工", "建工单"] and not any(i[0] == "tool_call" for i in service.saved))

async def test_weak_knowledge_sequential_and_simultaneous_tool_calls():
    svc, m0, _, e0 = await run_example("商品咨询", "商品有没有保修", confident=False)
    assert m0.agent_calls == 0 and svc.low_confidence == ["retrieval_low_conf"] and "不会猜测" in e0[-1].data["content"] and e0[-1].data["suggested_actions"] == ["转人工", "建工单"]
    _, m1, _, seq = await run_example("物流", "先查订单1001再查物流", [tool_call("query_order", '{"order_id":"1001"}', "order-1"), tool_call("query_logistics", '{"order_id":"1001"}', "logistics-1"), "订单已查询，包裹正在运输中。"])
    assert m1.agent_calls == 3 and len(seq[-1].data["tool_trace"]) == 2 and [e.data["status"] for e in seq if e.name == "tool_status"] == ["running", "succeeded", "running", "succeeded"]
    batch = tool_calls_chunk(("query_order", '{"order_id":"1001"}', "order-1"), ("query_logistics", '{"order_id":"1001"}', "logistics-1"))
    _, m2, _, sim = await run_example("订单", "先查订单 1001 当前状态，再查这个订单的物流", [batch, "两项均已查询。"])
    assert sim[-1].name == "done" and m2.agent_calls == 2 and [i["name"] for i in sim[-1].data["tool_trace"]] == ["query_order", "query_logistics"] and [e.data["status"] for e in sim if e.name == "tool_status"] == ["running", "succeeded", "running", "succeeded"]
    grouped, r1, r2 = m2.agent_histories[-1][-3:]
    assert isinstance(grouped, AIMessage) and [c["id"] for c in grouped.tool_calls] == ["order-1", "logistics-1"] and isinstance(r1, ToolMessage) and r1.tool_call_id == "order-1" and isinstance(r2, ToolMessage) and r2.tool_call_id == "logistics-1"

async def test_over_limit_tool_batch_and_partial_queries_fail_cleanly():
    oversized = tool_calls_chunk(*(("query_order", '{"order_id":"1001"}', f"order-{i}") for i in range(1, 4)))
    _, _, _, events = await run_example("订单", "核查订单 1001", [tool_call("query_order", '{"order_id":"1001"}', "order-0"), oversized])
    assert events[-1].name == "done" and "查询尚未完成" in events[-1].data["content"] and [i["call_id"] for i in events[-1].data["tool_trace"] if i["status"] == "succeeded"] == ["order-0"] and [i["status"] for i in events[-1].data["tool_trace"]] == ["succeeded", "failed", "failed", "failed"]
    batch = tool_calls_chunk(("query_logistics", '{"tracking_no":"DEMO1001"}', "log-1"), ("query_logistics", '{"tracking_no":"DEMO1002"}', "log-2"))
    _, _, _, partial = await run_script("查询订单1001与订单1002的物流", [{"intent": "物流", "confidence": 0.96, "task_kind": "progress_query"}], outputs=[tool_call("query_order", '{"order_id":"1001"}', "o-1"), tool_call("query_order", '{"order_id":"1002"}', "o-2"), batch])
    done = partial[-1]
    assert done.name == "done" and [t["status"] for t in done.data["tool_trace"]] == ["succeeded", "succeeded", "failed", "failed"] and "请提供订单号" not in done.data["content"] and "查询尚未完成" in done.data["content"] and done.data["suggested_actions"] == ["转人工"]

async def test_required_tools_reminder_enforces_fresh_lookup_and_respects_max_steps():
    dec = {"task_kind": "progress_query", "requested_lookups": ["query_order", "query_logistics"]}
    _, m1, _, ok = await run_example("订单", "先查订单 1001 当前状态，再查这个订单的物流，最后分别告诉我两项结果。", ["根据此前查询，订单和物流都已有结果。", tool_call("query_order", '{"order_id":"1001"}', "o-fresh"), tool_call("query_logistics", '{"order_id":"1001"}', "l-fresh"), "本轮重新查询了订单和物流。"], decision=dec)
    assert [i["name"] for i in ok[-1].data["tool_trace"]] == ["query_order", "query_logistics"] and ok[-1].data["content"] == "本轮重新查询了订单和物流。" and m1.agent_calls == 4
    _, m2, _, fail = await run_example("物流", "先查订单 1001 当前状态，再查这个订单的物流", ["根据旧结果，两项状态都已查询。"] * 3, decision=dec)
    assert m2.agent_calls == 3 and fail[-1].data["tool_trace"] == [] and "本轮实时查询尚未完成" in fail[-1].data["content"] and "旧结果" not in fail[-1].data["content"]
    m3 = LabelledModel("物流", outputs=["旧缓存答复1", "旧缓存答复2"], decision=dec)
    service = InMemoryWorkflow(m3, LabelledSearch(True))
    service._settings = service._settings.model_copy(update={"max_agent_steps": 1})
    capped = [e async for e in service.stream_turn(turn("先查订单1001状态再查物流"))]
    state = await checkpoint_state(service)
    assert capped[-1].name == "done" and m3.agent_calls == 2 and "本轮实时查询尚未完成" in capped[-1].data["content"] and state["agent_reminders"] == 1 and state["agent_steps"] == 1

async def test_repeated_calls_action_suggestion_and_three_call_bare_cap():
    _, _, _, rep = await run_example("订单", "再查一次订单 1001", [tool_call("query_order", '{"order_id":"1001"}', "order-first"), tool_call("query_order", '{"order_id":"1001"}', "order-second"), "订单已重新查询。"])
    assert [(i["call_id"], i["name"]) for i in rep[-1].data["tool_trace"]] == [("order-first", "query_order"), ("order-second", "query_order")]
    svc, _, _, sug = await run_example("人工", "请人工帮我核查订单", ["我可以帮您转人工。\n[建议选项:转人工]"])
    assert sug[-1].data["suggested_actions"] == ["转人工"] and "建议选项" not in sug[-1].data["content"] and not any(i[0] == "tool_call" for i in svc.saved)
    _, model, _, cap = await run_example("订单", "继续核查订单1001", [tool_call("query_order", '{"order_id":"1001"}', f"order-{i}") for i in range(4)])
    assert model.agent_calls == 4 and sum(i["status"] == "succeeded" for i in cap[-1].data["tool_trace"]) == 3 and cap[-1].data["tool_trace"][-1]["status"] == "failed" and "查询尚未完成" in cap[-1].data["content"]

async def test_history_recall_rules_edge_cases_and_fresh_logistics():
    for q in ("我之前查询的是哪个订单", "我刚才查的是哪笔订单？", "我们之前聊了什么", "总结一下我们之前的对话"):
        model, search = LabelledModel("其他", ["您之前查询的是订单1001（猫爬架）。这是本会话的历史记录，未重新查询。"]), LabelledSearch(True)
        events = [e async for e in InMemoryWorkflow(model, search).stream_turn(turn(q, [HumanMessage(content="先查订单1001当前状态，再查这个订单的物流"), AIMessage(content="订单1001，商品猫爬架，已签收。")]))]
        assert events[-1].name == "done" and "1001" in events[-1].data["content"] and model.agent_calls == 1 and search.calls == [] and events[-1].data["tool_trace"] == [] and model.tool_names == [] and any("猫爬架" in str(m.content) for m in model.agent_histories[0])
    for q in ("刚才那个订单的物流是什么", "我之前的订单现在能退吗", "我之前查询的是哪个订单，帮我重新查物流", "我刚才查的订单到哪了", "你好", "那个怎么弄", "我之前查的是哪个订单，帮我建工单"):
        assert not explicit_history_recall(q)
    m1 = LabelledModel("闲聊", ["当前会话没有此前的订单查询记录，无法确认您之前查询的订单。"])
    e1 = [e async for e in InMemoryWorkflow(m1, LabelledSearch(True)).stream_turn(turn("我之前查询的是哪个订单"))]
    assert "无法确认" in e1[-1].data["content"] and m1.agent_calls == 1 and m1.tool_names == [] and "不猜订单号" in str(m1.agent_histories[0][-1].content)
    m2 = LabelledModel("会话回顾", [tool_call("query_order", '{"order_id":"1001"}', "unexpected")])
    e2 = [e async for e in InMemoryWorkflow(m2, LabelledSearch(True)).stream_turn(turn("请提醒我前面那次查询的结果"))]
    assert e2[-1].name == "done" and "不执行新的业务查询" in e2[-1].data["content"] and e2[-1].data["tool_trace"] == [] and m2.agent_calls == 1 and m2.tool_names == []
    m3 = LabelledModel("物流", [tool_call("query_order", '{"order_id":"1001"}', "fresh"), "已重新查询订单1001。"])
    e3 = [e async for e in InMemoryWorkflow(m3, LabelledSearch(True)).stream_turn(turn("刚才那个订单的物流是什么", [HumanMessage(content="查订单1001")]))]
    assert e3[-1].name == "done" and [i["name"] for i in e3[-1].data["tool_trace"]] == ["query_order"] and "query_order" in m3.tool_names

async def test_recall_uses_owned_summary_and_does_not_cross_conversations(context_sessions, caplog):
    user = str(uuid4())
    async with context_sessions() as session, session.begin():
        convs = ConversationRepository(session)
        first, other = await convs.create(user), await convs.create(user)
        old = await MessageRepository(session).add_user(first.id, "此前业务消息")
        first.summary, first.summary_upto_msg_id, first.layer1_from_msg_id = "用户曾查询订单1001猫爬架的物流，查询结果为已签收。", old.id, old.id
    model = LabelledModel("其他", ["您此前查询订单1001猫爬架。", "本会话没有此前订单记录，无法确认。"])
    caplog.set_level("DEBUG", logger="app.workflow.memory")
    async with open_workflow(context_sessions, model, settings=wf_settings(model_context_window=100000)) as service:
        for cid in (first.id, other.id):
            _, events = await run_turn(service, ChatRequest(user_id=user, conversation_id=cid, message="我之前查询的是哪个订单"))
            assert events[-1].name == "done" and events[-1].data["tool_trace"] == []
        assert any("用户曾查询订单1001猫爬架" in str(m.content) for m in model.agent_histories[0]) and all("1001" not in str(m.content) for m in model.agent_histories[1])
        assert all("tool_schemas=[]" in r.message for r in caplog.records if r.message.startswith("model_ctx"))

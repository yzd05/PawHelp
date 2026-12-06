import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest

from app.workflow.understanding import classify_intent, explicit_order_ambiguity, explicit_order_id, explicit_order_ids, understanding_history
from tests.workflow_fakes import InMemoryWorkflow, KeywordModel, LabelledSearch, ScriptedUnderstandingModel, checkpoint_state, run_script, tool_call, turn

async def test_unknown_product_policy_reclassifies_then_retrieves_and_records_gap(caplog):
    caplog.set_level("INFO", logger="app.workflow")
    service, model, search, events = await run_script("猫抓板用旧了可以回收吗", [{"intent": "其他", "confidence": 0.9}, {"intent": "商品咨询", "confidence": 0.95, "task_kind": "general_information"}], history=[HumanMessage(content="查订单1001物流"), AIMessage(content="请提供更多物流信息。")], confident=False)
    assert events[-1].name == "done" and search.calls and model.agent_calls == 0 and model.classifier_calls == 2 and service.low_confidence == ["retrieval_low_conf"] and "intent=商品咨询" in caplog.text and "decision=execute" in caplog.text
    assert all(msgs[-1].content == "猫抓板用旧了可以回收吗" and sum(bool(m.additional_kwargs.get("current_question")) for m in msgs) == 1 for _, msgs in model.inputs)

async def test_general_return_policy_and_logistics_card_resume():
    _, m0, s0, e0 = await run_script("退货政策是什么", [{"intent": "退款退货", "confidence": 0.95, "task_kind": "general_information"}], outputs=["退货条件以政策为准。[1]"])
    assert e0[-1].name == "done" and s0.calls and e0[-1].data["tool_trace"] == [] and "申请退款" not in e0[-1].data["suggested_actions"] and m0.agent_calls == 1 and "content_types" not in s0.calls[0]
    svc, model, search, events = await run_script("查询订单物流", [{"intent": "物流", "confidence": 0.95, "task_kind": "progress_query"}], outputs=[tool_call("query_logistics", '{"tracking_no":"DEMO1001"}', "logistics-1"), "订单1001已签收。"])
    assert events[-1].name == "order_selection" and model.agent_calls == 0
    resumed = [e async for e in svc.resume_order("demo", 1, "1001", 1)]
    assert resumed[-1].name == "done" and model.classifier_calls == 1 and search.calls == [] and [t["name"] for t in resumed[-1].data["tool_trace"]] == ["query_order", "query_logistics"] and "订单 1001" in str(model.agent_histories[0][-1].content)

async def test_order_picked_from_card_is_queried_once_and_review_bounds():
    async def _follow(model, messages):
        done = {m.name for m in messages if isinstance(m, ToolMessage)}
        yield tool_call("query_order", '{"order_id":"1001"}', f"order-{model.agent_calls}") if "query_order" not in done else (tool_call("query_logistics", '{"tracking_no":"DEMO1001"}', "logistics-1") if "query_logistics" not in done else "订单1001已签收。")
    model = ScriptedUnderstandingModel([{"intent": "物流", "confidence": 0.95, "task_kind": "progress_query"}], stream_fn=_follow)
    service = InMemoryWorkflow(model, LabelledSearch())
    assert [e async for e in service.stream_turn(turn("前几天买的东西到哪了"))][-1].name == "order_selection"
    resumed = [e async for e in service.resume_order("demo", 1, "1001", 1)]
    assert resumed[-1].name == "done" and [t["name"] for t in resumed[-1].data["tool_trace"]] == ["query_order", "query_logistics"] and model.agent_calls == 2

    svc2, m2, s2, e2 = await run_script("那件到哪了", [{"intent": "物流", "confidence": 0.4, "clarification_question": "您要查询物流位置还是退货进度？"}] * 2)
    st2 = await checkpoint_state(svc2)
    assert e2[-1].name == "done" and "退货进度" in e2[-1].data["content"] and m2.classifier_calls == 2 and m2.agent_calls == 0 and s2.calls == [] and st2["intent"] == "物流" and st2["routing_decision"] == "clarify"
    retry = ScriptedUnderstandingModel([{"intent": "物流", "confidence": "high"}, {"intent": "物流", "confidence": 0.95}])
    assert (await classify_intent(retry, "json_mode", "查订单1001物流")).intent == "物流" and retry.classifier_calls == 2

@pytest.mark.parametrize("intent,question,history_q,clarify", [("商品咨询", "它可以洗吗", "猫窝和猫抓板分别是什么材质？", "您指猫窝还是猫抓板？"), ("售后", "它的保修政策是什么", "饮水机和猫窝分别有什么特点？", "您指饮水机还是猫窝？"), ("退款退货", "它的退货政策是什么", "饮水机和猫窝分别有什么特点？", "您指饮水机还是猫窝？")])
async def test_ambiguous_product_or_policy_clarifies_before_retrieval(intent, question, history_q, clarify):
    _, model, search, events = await run_script(question, [{"intent": intent, "confidence": 0.95, "task_kind": "general_information"}], resolution={"question": question, "reference_status": "ambiguous", "clarification_question": clarify}, history=[HumanMessage(content=history_q)])
    assert events[-1].name == "done" and clarify.rstrip("？") in events[-1].data["content"] and not search.calls and model.agent_calls == 0

@pytest.mark.parametrize("intent,task_kind,question,res_status,res_q", [
    ("物流", "progress_query", "订单1001和订单1002，那个订单物流到哪了", "ambiguous", "订单1001和订单1002，那个订单物流到哪了"),
    ("退款退货", "order_specific", "订单1001和订单1002，那个订单能退吗", "ambiguous", "订单1001和订单1002，那个订单能退吗"),
    ("物流", "progress_query", "订单1001和订单1002，那个订单物流到哪了", "resolved", "订单1001的物流到哪了"),
])
async def test_two_order_numbers_require_selection_and_resume_with_chosen_order(intent, task_kind, question, res_status, res_q):
    service, model, search, events = await run_script(question, [{"intent": intent, "confidence": 0.95, "task_kind": task_kind}], resolution={"question": res_q, "reference_status": res_status, "clarification_question": "您指订单1001还是1002？"}, outputs=["已核查所选订单1002。[1]" if intent == "退款退货" else "已核查所选订单1002。"])
    assert events[-1].name == "order_selection" and model.agent_calls == 0 and not search.calls and not any(e.name == "tool_status" for e in events)
    resumed = [e async for e in service.resume_order("demo", 1, "1002", 1)]
    state = await checkpoint_state(service)
    assert resumed[-1].name == "done" and model.classifier_calls == 1 and state["order_id"] == "1002" and json.loads(state["order_observation"])["order_id"] == "1002" and state["question"].startswith("针对用户本次明确选择的订单 1002") and bool(search.calls) == (intent == "退款退货")

async def test_refund_progress_ungrounded_resolver_and_understanding_history():
    svc, m0, s0, e0 = await run_script("我的退款处理进度到哪了", [{"intent": "退款退货", "confidence": 0.95, "task_kind": "progress_query"}], outputs=["请以实际进度查询结果为准。"])
    assert e0[-1].name == "order_selection" and [e async for e in svc.resume_order("demo", 1, "1001", 1)][-1].name == "done" and m0.classifier_calls == 1 and not s0.calls and m0.agent_calls == 1 and (await checkpoint_state(svc))["route"] == "business"
    _, m1, _, e1 = await run_script("它能退吗", [{"intent": "退款退货", "confidence": 0.95, "task_kind": "order_specific"}], resolution={"question": "订单1001能退吗", "reference_status": "resolved"}, history=[AIMessage(content="我猜您指订单1001。")])
    assert e1[-1].name == "order_selection" and m1.agent_calls == 0
    kw = KeywordModel()
    assert [e async for e in InMemoryWorkflow(kw, LabelledSearch()).stream_turn(turn("能退吗"))][-1].name == "order_selection" and kw.agent_calls == 0
    raw = "猫抓板用旧了可以回收吗"
    ctx = understanding_history([HumanMessage(content="查订单1001"), AIMessage(content="还查询过订单9999"), ToolMessage(content='{"order_id":"1001","product":"猫爬架"}', name="query_order", tool_call_id="order-1", id="obs-1"), HumanMessage(content=raw)], raw, summary="用户曾询问物流。")
    mat = json.loads(str(ctx[0].content).split("\n", 1)[1])
    assert [o["order_id"] for o in mat["queried_orders"]] == ["1001"] and mat["queried_orders"][0]["message_id"] == "obs-1" and ctx[-1].content == raw and sum(m.content == raw for m in ctx) == 1

@pytest.mark.parametrize("question,intent,task_kind,expected", [("猫抓板能回收吗", "商品咨询", "general_information", "knowledge"), ("退货政策是什么", "退款退货", "general_information", "knowledge"), ("查订单1001物流", "物流", "progress_query", "business"), ("饮水机保修政策是什么", "售后", "general_information", "knowledge"), ("查询订单1001退货进度", "售后", "progress_query", "business"), ("查询订单1001退款进度", "退款退货", "progress_query", "business")])
async def test_next_turn_clears_ticket_collection_when_topic_changes(question, intent, task_kind, expected):
    service = InMemoryWorkflow(ScriptedUnderstandingModel([{"intent": "人工", "confidence": 0.95}, {"intent": intent, "confidence": 0.95, "task_kind": task_kind}], ["请描述工单问题。", "已处理。[1]"]), LabelledSearch(True))
    assert [e async for e in service.stream_turn(turn("帮我建个工单"))][-1].name == "done"
    second = [e async for e in service.stream_turn(turn(question))]
    state = await checkpoint_state(service)
    assert second[-1].name == "done" and state["route"] == expected and state["ticket_requested"] is False and all(t["name"] != "create_ticket" for t in second[-1].data["tool_trace"])

async def test_multiturn_fanout_dedup_and_unknown_or_invalid_intent_clarification():
    model, search = KeywordModel(), LabelledSearch()
    service = InMemoryWorkflow(model, search)
    assert [e async for e in service.stream_turn(turn("订单1001的物流到哪了"))][-1].name == "done"
    second = [e async for e in service.stream_turn(turn("它能退吗", [HumanMessage(content="订单1001的物流到哪了")]))]
    assert second[-1].name == "done" and any(k == "IntentDecision" and q == "订单1001的猫爬架能退吗" for k, q in model.structured) and len(search.queries) == 3 and all("content_types" not in kw for _, kw in search.queries) and len(second[-1].data["sources"]) == 1 and [i["name"] for i in second[-1].data["tool_trace"]] == ["query_order"]
    assert [e async for e in service.stream_turn(turn("再看订单1001的物流"))][-1].name == "done" and len(search.queries) == 3
    state = await checkpoint_state(service)
    assert state["order_observation"] == "" and state["refund_available"] is False
    for q in ("那个怎么弄", "怪问题"):
        m, s = KeywordModel(), LabelledSearch()
        evs = [e async for e in InMemoryWorkflow(m, s).stream_turn(turn(q))]
        assert evs[-1].name == "done" and "补充" in evs[-1].data["content"] and m.agent_calls == 0 and s.queries == []

def test_explicit_order_parsing_and_ambiguity_rules():
    assert all(explicit_order_id(q) == "1001" for q in ("我需要处理1001订单", "我需要处理订单1001", "订单号：1001需要处理", "我需要处理1001号订单", "单号 # 1001", "1001 订单需要处理"))
    assert all(explicit_order_id(q) is None for q in ("售价1001元", "型号1001", "1001", "手机号13800138000", "订单123456789012345678901", "123456789012345678901订单"))
    assert all(explicit_order_ids("订单1001，" + d) == ["1001"] for d in ("1002元", "13800138000是手机号", "1002是型号", "13800138000联系我", "20261013收到的", "13800138000", "20261013"))
    assert explicit_order_ids("订单1001，订单1002") == ["1001", "1002"] and explicit_order_ids("订单1001和1002和1003的物流") == ["1001", "1002", "1003"]
    assert all(not explicit_order_ambiguity(q) for q in ("分别查询订单1001和订单1002的物流", "查询订单1001和订单1001，那个订单到哪了", "订单1001和订单1002，那个订单，我指的是订单1002，到哪了", "订单1001的物流到哪了", "1001订单和订单1001，那个订单物流到哪了", "分别查询1001订单和1002订单的物流"))

@pytest.mark.parametrize("question", ["我需要处理订单1001，13800138000联系我", "我需要处理订单1001，20261013收到的", "我需要处理1001订单", "我需要处理订单1001"])
async def test_unique_explicit_order_bypasses_ambiguous_flag_and_binds_order(question):
    service, model, _, events = await run_script(question, [{"intent": "订单", "confidence": 0.95, "task_kind": "order_specific"}], resolution={"question": question, "reference_status": "ambiguous", "clarification_question": "请选择订单"}, outputs=["请补充您希望对这笔订单办理的事项。"], history=[HumanMessage(content="之前查询了订单1002")])
    state = await checkpoint_state(service)
    assert events[-1].name == "done" and not any(e.name == "order_selection" for e in events) and state["order_id"] == "1001" and json.loads(state["order_observation"])["order_id"] == "1001" and [i["name"] for i in events[-1].data["tool_trace"]] == ["query_order"] and model.agent_calls == 1

async def test_explicit_order_override_inverse_ambiguity_and_unknown_guards():
    for rewritten in ("我需要处理订单1002", "我需要处理这笔订单"):
        svc, _, _, evs = await run_script("我需要处理订单1001", [{"intent": "售后", "confidence": 0.95, "task_kind": "order_specific"}], resolution={"question": rewritten, "reference_status": "resolved"}, confident=False, history=[HumanMessage(content="此前处理的是订单1002")])
        assert evs[-1].name == "done" and not any(e.name == "order_selection" for e in evs) and (await checkpoint_state(svc))["order_id"] == "1001"
    _, m1, s1, e1 = await run_script("我需要处理1001订单", [{"intent": "售后", "confidence": 0.95, "task_kind": "order_specific"}], resolution={"question": "我需要处理1001订单", "reference_status": "ambiguous"}, confident=False)
    assert e1[-1].name == "done" and s1.calls and not any(e.name == "order_selection" for e in e1) and e1[-1].data["tool_trace"][0]["name"] == "query_order" and m1.agent_calls == 0
    for orders in ("1001订单和1002订单", "订单1001和1002", "1001和1002订单"):
        q = orders + "，那个订单物流到哪了"
        assert explicit_order_ambiguity(q)
        _, m2, s2, e2 = await run_script(q, [{"intent": "物流", "confidence": 0.95, "task_kind": "progress_query"}], resolution={"question": q, "reference_status": "clear"})
        assert e2[-1].name == "order_selection" and not s2.calls and m2.agent_calls == 0 and not any(e.name == "tool_status" for e in e2)
    _, m3, _, e3 = await run_script("我需要处理9999订单", [{"intent": "订单", "confidence": 0.95, "task_kind": "order_specific"}], resolution={"question": "我需要处理9999订单", "reference_status": "ambiguous"})
    assert e3[-1].name == "order_selection" and m3.agent_calls == 0 and "9999" not in {str(o["order_id"]) for o in e3[-1].data["orders"]}

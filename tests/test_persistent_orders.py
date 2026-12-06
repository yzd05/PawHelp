import asyncio
from datetime import datetime, timedelta, timezone
import json
from random import Random
from uuid import uuid4

from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.database.models import Order, RefundRequest, Shipment, ShipmentEvent, Ticket
from app.main import create_app
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.orders import OrderNotFound, OrderRepository
from app.services.orders import OrderData
from app.tools.business import ToolRuntime, build_business_tools
from tests.fakes import FakeCombinedModel, fake_settings
from tests.workflow_fakes import cleanup_mysql

@pytest.fixture
async def owned_data(mysql_session):
    factory, users, cids = async_sessionmaker(mysql_session.bind, expire_on_commit=False), [str(uuid4()), str(uuid4())], []
    try:
        yield factory, users, cids
    finally:
        await cleanup_mysql(factory, cids=cids, users=users)

def _client(factory):
    app = create_app(settings=fake_settings(), model=FakeCombinedModel(), session_factory=factory, tool_chat_service=object())
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")

async def _rows(factory, cls, cid):
    async with factory() as session:
        return list(await session.scalars(select(cls).where(cls.conversation_id == cid)))

async def test_tools_cards_and_restart_share_the_same_persisted_snapshot(owned_data):
    factory, (owner, _), _ = owned_data
    cards = await OrderData(factory).list_orders(owner)
    assert [c["order_id"] for c in cards] == ["1001", "1002", "1003", "1004"]
    t1 = {t.name: t for t in build_business_tools(ToolRuntime(1, factory, Random(1), user_id=owner))}
    t2 = {t.name: t for t in build_business_tools(ToolRuntime(2, factory, Random(55), user_id=owner))}
    assert json.loads(await t1["query_order"].ainvoke({"order_id": "1001"})) == cards[0]
    assert await t1["query_order"].ainvoke({"order_id": "1001"}) == await t2["query_order"].ainvoke({"order_id": "1001"}) and await OrderData(factory).list_orders(owner) == cards
    by_trk = json.loads(await t1["query_logistics"].ainvoke({"tracking_no": cards[0]["tracking_no"]}))
    assert by_trk == json.loads(await t2["query_logistics"].ainvoke({"order_id": "1001"})) and by_trk["status"] == cards[0]["status"] == "delivered" and by_trk["trace"][-1]["occurred_at"] == cards[0]["delivered_at"]
    async with _client(factory) as client:
        resp = await client.get("/v1/orders", headers={"X-Demo-User-Id": owner})
        assert resp.status_code == 200 and resp.json() == cards

async def test_owned_tracking_and_unknown_orders_do_not_leak_or_invent_data(owned_data):
    factory, (owner, stranger), _ = owned_data
    data = OrderData(factory)
    cards, foreign = await data.list_orders(owner), await data.list_orders(stranger)
    assert cards[0]["tracking_no"] != foreign[0]["tracking_no"]
    tools = {t.name: t for t in build_business_tools(ToolRuntime(1, factory, Random(0), user_id=owner))}
    assert json.loads(await tools["query_order"].ainvoke({"order_id": "9999"})) == json.loads(await tools["query_logistics"].ainvoke({"tracking_no": foreign[0]["tracking_no"]})) == {"code": "order_not_found", "error": "没有找到您的这笔订单"}
    with pytest.raises(OrderNotFound):
        await data.get_logistics(owner, order_id="1002", tracking_no=cards[0]["tracking_no"])
    with pytest.raises(ValueError):
        await tools["query_logistics"].ainvoke({})
    with pytest.raises(ValueError):
        await tools["query_order"].ainvoke({"order_id": "1001", "user_id": stranger})

async def test_unpaid_old_signed_preserve_existing_and_concurrent_seed(owned_data):
    factory, (owner, second_user), _ = owned_data
    data, anchor = OrderData(factory), datetime(2026, 10, 2, 0, 0, tzinfo=timezone.utc)
    async with factory() as session, session.begin():
        assert await OrderRepository(session).seed_demo(owner, at=anchor)
    cards = await data.list_orders(owner)
    assert cards[2]["status"] == "pending_payment" and cards[2]["tracking_no"] is None and cards[2]["shipped_at"] is None
    assert (await data.get_logistics(owner, order_id="1003"))["trace"] == [] and (await data.get_logistics(owner, order_id="1003"))["status"] == "not_shipped"
    assert anchor - datetime.fromisoformat(cards[0]["delivered_at"]) == timedelta(days=2) and anchor - datetime.fromisoformat(cards[3]["delivered_at"]) == timedelta(days=10)
    for card in (cards[0], cards[1], cards[3]):
        log = await data.get_logistics(owner, tracking_no=card["tracking_no"])
        times = [datetime.fromisoformat(i["occurred_at"]) for i in log["trace"]]
        assert times == sorted(times) and all(i["occurred_at"].endswith("Z") for i in log["trace"]) and log["trace"][-1]["location"] == log["location"]
    async with factory() as session, session.begin():
        (await session.get(Order, (owner, "1001"))).product = "人工修改的商品"
    async with factory() as session, session.begin():
        assert not await OrderRepository(session).seed_demo(owner, at=datetime(2040, 1, 1, tzinfo=timezone.utc))
    after = await OrderData(factory).list_orders(owner)
    assert after[0]["product"] == "人工修改的商品" and [r["created_at"] for r in cards] == [r["created_at"] for r in after]

    first, second = await asyncio.gather(OrderData(factory).list_orders(second_user), OrderData(factory).list_orders(second_user))
    assert first == second and len(first) == 4
    async with factory() as session:
        assert await session.scalar(select(func.count()).select_from(Order).where(Order.user_id == second_user)) == 4
        assert await session.scalar(select(func.count()).select_from(Shipment).where(Shipment.user_id == second_user)) == 3
        tracking = select(Shipment.tracking_no).where(Shipment.user_id == second_user)
        assert await session.scalar(select(func.count()).select_from(ShipmentEvent).where(ShipmentEvent.tracking_no.in_(tracking))) == 8

async def test_refund_application_requires_explicit_bound_form_submission(owned_data):
    factory, (owner, _), cids = owned_data
    async with factory() as session, session.begin():
        cid = (await ConversationRepository(session).create(owner)).id
        cids.append(cid)
        await OrderRepository(session).seed_demo(owner)
        msgs = MessageRepository(session)
        await msgs.add_user(cid, "订单1001能退吗")
        offered_id = (await msgs.add_assistant(cid, "请核对政策。[1]", suggested_actions=["申请退款"], related_order_id="1001")).id
        not_offered_id = (await msgs.add_assistant(cid, "普通回答", suggested_actions=[])).id
        unpaid_id = (await msgs.add_assistant(cid, "不应申请退款", suggested_actions=["申请退款"], related_order_id="1003")).id
    path, payload = f"/v1/conversations/{cid}/refund-requests", {"user_id": owner, "message_id": offered_id, "order_id": "1001", "reason": "七天无理由", "description": "商品完好"}
    async with _client(factory) as client:
        hist = await client.get(f"/v1/conversations/{cid}/messages", headers={"X-Demo-User-Id": owner})
        pub = next(i for i in hist.json() if i["id"] == offered_id)
        assert hist.status_code == 200 and pub["suggested_actions"] == ["申请退款"] and pub["related_order_id"] == "1001"
        for patch, code in (({"reason": "随便"}, 422), ({"user_id": str(uuid4())}, 404), ({"message_id": not_offered_id}, 403), ({"order_id": "1002"}, 403), ({"message_id": unpaid_id, "order_id": "1003"}, 409)):
            assert (await client.post(path, json={**payload, **patch})).status_code == code
        assert await _rows(factory, RefundRequest, cid) == []
        first, rep, conflict = await client.post(path, json=payload), await client.post(path, json=payload), await client.post(path, json={**payload, "reason": "质量问题"})
        assert first.status_code == rep.status_code == 200 and first.json() == rep.json() and conflict.status_code == 409 and first.json()["status"] == "待人工审核" and first.json()["created_at"].endswith("Z")
        rows = await _rows(factory, RefundRequest, cid)
        assert len(rows) == 1 and (rows[0].order_id, rows[0].order_user_id, rows[0].reason) == ("1001", owner, "七天无理由") and datetime.fromisoformat(first.json()["created_at"]).astimezone(timezone.utc).replace(tzinfo=None) == rows[0].created_at

async def test_ticket_is_written_only_by_owned_explicit_click(owned_data):
    factory, (owner, _), cids = owned_data
    async with factory() as session, session.begin():
        cid = (await ConversationRepository(session).create(owner)).id
        cids.append(cid)
        msgs = MessageRepository(session)
        await msgs.add_user(cid, "我要投诉订单1001")
        offered_id = (await msgs.add_assistant(cid, "很抱歉", suggested_actions=["转人工", "建工单"])).id
        not_offered_id = (await msgs.add_assistant(cid, "普通回复", suggested_actions=[])).id
    path, payload = f"/v1/conversations/{cid}/tickets", {"user_id": owner, "message_id": offered_id, "ticket_type": "咨询", "description": "请核查页面付款时的错误提示"}
    async with _client(factory) as client:
        for body, code in (({"user_id": owner, "message_id": offered_id}, 422), ({**payload, "description": "   "}, 422), ({**payload, "ticket_type": "其他"}, 422), ({**payload, "message_id": not_offered_id}, 403), ({**payload, "user_id": str(uuid4())}, 404)):
            assert (await client.post(path, json=body)).status_code == code
        assert await _rows(factory, Ticket, cid) == []
        first, second = await client.post(path, json=payload), await client.post(path, json=payload)
        assert first.status_code == second.status_code == 200 and first.json() == second.json() and first.json()["created_at"].endswith("Z")
        rows = await _rows(factory, Ticket, cid)
        assert len(rows) == 1 and rows[0].ticket_type == "咨询" and rows[0].description == payload["description"] and datetime.fromisoformat(first.json()["created_at"]).astimezone(timezone.utc).replace(tzinfo=None) == rows[0].created_at

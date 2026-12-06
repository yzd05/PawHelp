from datetime import UTC, datetime, timedelta
import json
from random import Random

from mcp.server.fastmcp import Context

from mcp_servers.scenario import DemoId, create_demo_mcp, verified_scenario

mcp = create_demo_mcp("PawHelp aftersales demo", "MCP_AFTERSALES_PORT", "8102")

@mcp.tool(description="查询演示订单保修状态；不是店铺政策承诺。")
async def query_warranty(order_id: DemoId, ctx: Context) -> str:
    value = await verified_scenario(ctx, "order_id", order_id, "订单与可信场景不匹配")
    until = datetime.fromisoformat(signed) + timedelta(days=365) if (signed := value.get("delivered_at")) else None
    return json.dumps({
        "order_id": order_id, "is_demo": True,
        "status": "在保" if until and until > datetime.now(UTC) else "尚未起保或已过期",
        "warranty_until": until.isoformat() if until else None,
        "message": "演示服务按签收日起一年模拟保修，不代表真实商品保修政策。",
    }, ensure_ascii=False)

@mcp.tool(description="查询固定种子的演示退货进度，不执行退款，不代表退款申请表的真实处理状态。")
async def query_return_progress(order_id: DemoId, ctx: Context) -> str:
    await verified_scenario(ctx, "order_id", order_id, "订单与可信场景不匹配")
    status = Random("return-demo:" + order_id).choice(("暂无演示退货记录", "演示审核中", "演示待寄回"))
    return json.dumps({
        "order_id": order_id, "is_demo": True, "status": status,
        "message": "独立模拟进度；不代表真实退款成功或本地退款申请已处理。",
    }, ensure_ascii=False)

if __name__ == "__main__":
    mcp.run(transport="streamable-http")

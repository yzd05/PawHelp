from datetime import datetime
import json
from zoneinfo import ZoneInfo

from mcp.server.fastmcp import Context

from mcp_servers.scenario import DemoId, create_demo_mcp, verified_scenario

mcp = create_demo_mcp("PawHelp logistics demo", "MCP_LOGISTICS_PORT", "8101")
_LOCAL = ZoneInfo("Asia/Shanghai")
_KEYS = ("order_id", "tracking_no", "carrier", "status", "status_label", "location", "trace", "updated_at", "estimated_delivery_at", "is_demo")

def local_text(utc_value: str | None) -> str | None:
    return datetime.fromisoformat(utc_value).astimezone(_LOCAL).strftime("%Y/%m/%d %H:%M:%S") + "（香港/北京时间）" if utc_value else utc_value

@mcp.tool(description="用查询订单返回的运单号查询演示物流轨迹；仅当前用户的演示运单。时间已是香港/北京时间，回答时原样引用。")
async def query_logistics(tracking_no: DemoId, ctx: Context) -> str:
    scenario = await verified_scenario(ctx, "tracking_no", tracking_no, "运单与可信场景不匹配")
    result = {k: scenario[k] for k in _KEYS if k in scenario}
    for key in ("updated_at", "estimated_delivery_at"):
        if key in result:
            result[key] = local_text(result[key])
    if "trace" in result:
        result["trace"] = [{**event, "occurred_at": local_text(event.get("occurred_at"))} for event in result["trace"]]
    return json.dumps(result, ensure_ascii=False)

if __name__ == "__main__":
    mcp.run(transport="streamable-http")

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class OrderArgs(BaseModel):

    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(min_length=1, max_length=64)


class LogisticsArgs(BaseModel):

    model_config = ConfigDict(extra="forbid")
    tracking_no: str | None = Field(default=None, min_length=1, max_length=64, description="运单号，由查询订单返回")
    order_id: str | None = Field(default=None, min_length=1, max_length=64, description="兼容旧调用的订单号")

    @model_validator(mode="after")
    def require_identifier(self):
        if not self.tracking_no and not self.order_id:
            raise ValueError("tracking_no or order_id is required")
        return self


class ProductArgs(BaseModel):

    product: str = Field(min_length=1, max_length=200)


class FAQArgs(BaseModel):

    keyword: str = Field(min_length=1, max_length=100)


class TicketArgs(BaseModel):

    model_config = ConfigDict(extra="forbid")
    description: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    ticket_type: Literal["售后", "投诉", "咨询"]

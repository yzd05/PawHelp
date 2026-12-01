import logging
from collections.abc import Sequence
from typing import Protocol

from langchain_core.messages import BaseMessage

from app.prompts import render_after_sales_extraction_messages
from app.schemas import AfterSalesExtraction

logger = logging.getLogger(__name__)


class StructuredRunnable(Protocol):

    async def ainvoke(self, messages: Sequence[BaseMessage]) -> object: ...


class StructuredOutputModel(Protocol):

    def with_structured_output(
        self, schema: type[AfterSalesExtraction], *, method: str
    ) -> StructuredRunnable: ...


class StructuredOutputError(Exception):
    pass


class AfterSalesExtractor:

    def __init__(self, model: StructuredOutputModel, *, method: str) -> None:
        self._structured_model = model.with_structured_output(
            AfterSalesExtraction,
            method=method,
        )

    async def extract(self, description: str) -> AfterSalesExtraction:

        try:
            result = await self._structured_model.ainvoke(
                render_after_sales_extraction_messages(description)
            )
            return AfterSalesExtraction.model_validate(result)
        except Exception as error:
            logger.warning(
                "structured_output_error exception_class=%s", type(error).__name__
            )
            raise StructuredOutputError() from None

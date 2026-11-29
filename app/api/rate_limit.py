"""Bounded in-memory rate limiting and daily budget circuit breaker for public demos."""

from collections import OrderedDict, deque
from collections.abc import Callable
from ipaddress import ip_address
import time

from fastapi import HTTPException, Request

_MINUTE_SECONDS = 60.0
_DAY_SECONDS = 86_400.0
_MAX_TRACKED_IPS = 4096


def extract_client_ip(request: Request, *, trust_proxy_headers: bool = False) -> str:
    """Resolve caller IP, trusting X-Forwarded-For only behind a configured proxy.

    The trusted proxy appends the real peer address last; earlier entries are
    client-supplied and can be forged, so only the rightmost valid entry counts.
    """

    if trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        for candidate in reversed(forwarded.split(",")):
            cleaned = candidate.strip()
            if not cleaned:
                continue
            try:
                return str(ip_address(cleaned))
            except ValueError:
                continue
        real_ip = request.headers.get("x-real-ip", "").strip()
        if real_ip:
            try:
                return str(ip_address(real_ip))
            except ValueError:
                pass
    if request.client and request.client.host:
        return str(request.client.host)
    return "unknown"


class ChatRateLimiter:
    """Protect public LLM chat routes with per-IP windows and a global daily cap."""

    def __init__(
        self,
        *,
        per_minute: int = 0,
        per_day: int = 0,
        global_daily_limit: int = 0,
        trust_proxy_headers: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.per_minute = max(0, int(per_minute))
        self.per_day = max(0, int(per_day))
        self.global_daily_limit = max(0, int(global_daily_limit))
        self.trust_proxy_headers = bool(trust_proxy_headers)
        self._clock = clock
        self._by_ip: OrderedDict[str, tuple[deque[float], deque[float]]] = OrderedDict()
        self._global_day: deque[float] = deque()

    @property
    def enabled(self) -> bool:
        return bool(
            self.per_minute > 0 or self.per_day > 0 or self.global_daily_limit > 0
        )

    @staticmethod
    def _prune(window: deque[float], cutoff: float) -> None:
        while window and window[0] <= cutoff:
            window.popleft()

    @staticmethod
    def _retry_after(window: deque[float], span: float, now: float) -> int:
        if not window:
            return 1
        remaining = int(span - (now - window[0])) + 1
        return max(1, remaining)

    def check_and_consume(self, request: Request) -> None:
        """Raise HTTP 429 before invoking paid models when any configured quota is full."""

        if not self.enabled:
            return
        now = self._clock()
        minute_cutoff = now - _MINUTE_SECONDS
        day_cutoff = now - _DAY_SECONDS

        self._prune(self._global_day, day_cutoff)
        ip = extract_client_ip(
            request, trust_proxy_headers=self.trust_proxy_headers
        )
        buckets = self._by_ip.get(ip)
        if buckets is None:
            buckets = (deque(), deque())
            self._by_ip[ip] = buckets
            while len(self._by_ip) > _MAX_TRACKED_IPS:
                self._by_ip.popitem(last=False)
        else:
            self._by_ip.move_to_end(ip)

        minute_q, day_q = buckets
        self._prune(minute_q, minute_cutoff)
        self._prune(day_q, day_cutoff)

        if self.per_minute > 0 and len(minute_q) >= self.per_minute:
            retry_after = self._retry_after(minute_q, _MINUTE_SECONDS, now)
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "rate_limit_exceeded",
                    "message": "您的提问频率稍快，请稍候片刻再试，或先浏览检索评测与知识库看板。",
                },
                headers={"Retry-After": str(retry_after)},
            )

        if self.per_day > 0 and len(day_q) >= self.per_day:
            retry_after = self._retry_after(day_q, _DAY_SECONDS, now)
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "daily_ip_limit_exceeded",
                    "message": "您今日的公开对话体验次数已达上限，仍可自由查阅检索评测与知识库看板。",
                },
                headers={"Retry-After": str(retry_after)},
            )

        if self.global_daily_limit > 0 and len(self._global_day) >= self.global_daily_limit:
            retry_after = self._retry_after(self._global_day, _DAY_SECONDS, now)
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "global_daily_budget_exceeded",
                    "message": "今日全站公开对话体验额度已用完，欢迎直接浏览检索评测与知识运营后台。",
                },
                headers={"Retry-After": str(retry_after)},
            )

        minute_q.append(now)
        day_q.append(now)
        self._global_day.append(now)

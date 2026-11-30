"""Async SQLAlchemy engine and session-factory construction."""

from contextlib import suppress
from pathlib import Path
import ssl

import certifi
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings

MYSQL_UTC_INIT_COMMAND = "SET time_zone='+00:00'"
_ASYNC_DRIVER_PREFIXES = ("mysql://", "mysql+pymysql://", "mysql+mysqldb://")
_STRIP_SSL_QUERY_KEYS = frozenset(
    {
        "ssl",
        "ssl_ca",
        "ssl_mode",
        "sslmode",
        "sslMode",
        "ssl_verify_cert",
        "ssl_verify_identity",
    }
)


def prepare_mysql_url_and_connect_args(raw_url: str) -> tuple[str, dict[str, object]]:
    """Normalize MySQL driver prefix and attach verified TLS for cloud hosts like TiDB."""

    normalized = raw_url.strip()
    for prefix in _ASYNC_DRIVER_PREFIXES:
        if normalized.startswith(prefix):
            normalized = "mysql+asyncmy://" + normalized[len(prefix) :]
            break

    connect_args: dict[str, object] = {}
    with suppress(ArgumentError, ValueError):
        parsed = make_url(normalized)
        if parsed.get_backend_name() == "mysql":
            connect_args["init_command"] = MYSQL_UTC_INIT_COMMAND
            query = dict(parsed.query)
            host = (parsed.host or "").lower()
            wants_tls = host.endswith(".tidbcloud.com") or any(
                key in query and str(query[key]).lower() not in {"0", "false", "disabled", "disable"}
                for key in _STRIP_SSL_QUERY_KEYS
            )
            raw_ca = str(query.get("ssl_ca") or "").strip()
            cleaned_query = {
                k: v for k, v in query.items() if k not in _STRIP_SSL_QUERY_KEYS
            }
            if cleaned_query != query:
                parsed = parsed.set(query=cleaned_query)
                normalized = parsed.render_as_string(hide_password=False)
            if wants_tls:
                cafile = raw_ca if raw_ca and Path(raw_ca).is_file() else certifi.where()
                connect_args["ssl"] = ssl.create_default_context(cafile=cafile)
    return normalized, connect_args


def create_async_engine_from_settings(
    settings: Settings,
    *,
    pool_size: int | None = None,
    max_overflow: int | None = None,
    pool_recycle: int | None = None,
) -> AsyncEngine:
    """Create an async MySQL engine anchored to UTC without exposing credentials."""

    url, connect_args = prepare_mysql_url_and_connect_args(
        settings.database_url.get_secret_value()
    )
    backend = ""
    with suppress(ArgumentError, ValueError):
        backend = make_url(url).get_backend_name()
    is_sqlite = backend == "sqlite" or url.lstrip().lower().startswith("sqlite")
    engine_kwargs: dict[str, object] = {
        "pool_pre_ping": True,
        "connect_args": connect_args,
    }
    if not is_sqlite:
        engine_kwargs.update(
            pool_size=getattr(settings, "db_pool_size", 10) if pool_size is None else pool_size,
            max_overflow=getattr(settings, "db_max_overflow", 20) if max_overflow is None else max_overflow,
            pool_recycle=(
                getattr(settings, "db_pool_recycle_seconds", 1800) if pool_recycle is None else pool_recycle
            ),
        )
    return create_async_engine(url, **engine_kwargs)


def create_session_factory(
    engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    """Return independent async sessions that retain committed ORM values."""

    return async_sessionmaker(engine, expire_on_commit=False)

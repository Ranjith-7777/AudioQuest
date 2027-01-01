"""SQLAlchemy engine, metadata and session dependencies."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import MetaData, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import Settings


NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def create_engine_for_settings(settings: Settings):
    connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
    return create_engine(settings.database_url, connect_args=connect_args, pool_pre_ping=True, future=True)


def create_session_factory(settings: Settings):
    return sessionmaker(bind=create_engine_for_settings(settings), autoflush=False, expire_on_commit=False, class_=Session)


def init_schema(settings: Settings) -> None:
    from backend import models  # noqa: F401 - register mapped tables

    engine = create_engine_for_settings(settings)
    Base.metadata.create_all(engine)


def get_session(settings: Settings) -> Generator[Session, None, None]:
    session_factory = create_session_factory(settings)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()

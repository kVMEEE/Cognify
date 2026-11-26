from datetime import datetime, timezone
from sqlalchemy import create_engine, String, JSON, DateTime, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session
from .config import settings

settings.data_dir.mkdir(parents=True, exist_ok=True)
engine = create_engine(settings.database_url, **({"connect_args": {"check_same_thread": False}} if settings.database_url.startswith("sqlite") else {}))


class Base(DeclarativeBase):
    pass


class Record(Base):
    __tablename__ = "records"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    kind: Mapped[str] = mapped_column(String(30), index=True)
    owner: Mapped[str] = mapped_column(String(100), index=True)
    kb_id: Mapped[str] = mapped_column(String(100), index=True)
    payload: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def initialize():
    Base.metadata.create_all(engine)


def put(id, kind, owner, kb_id, payload):
    with Session(engine) as session:
        session.merge(Record(id=id, kind=kind, owner=owner, kb_id=kb_id, payload=payload))
        session.commit()


def get(id, owner, kind=None):
    with Session(engine) as session:
        record = session.get(Record, id)
        if not record or record.owner != owner or (kind and record.kind != kind):
            return None
        return record.payload


def listing(kind, owner, kb_id=None):
    with Session(engine) as session:
        query = select(Record).where(Record.kind == kind, Record.owner == owner)
        if kb_id is not None:
            query = query.where(Record.kb_id == kb_id)
        return [r.payload for r in session.scalars(query.order_by(Record.created_at.desc()))]


def delete(id, owner):
    with Session(engine) as session:
        record = session.get(Record, id)
        if record and record.owner == owner:
            session.delete(record)
            session.commit()

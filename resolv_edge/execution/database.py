"""Explicit fresh SQLite research database; never reads product configuration."""
import os
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker


def research_path():
    raw = os.environ.get("EDGE_RESEARCH_DB", "")
    path = Path(raw)
    if not raw or not path.is_absolute() or not path.parent.name.startswith("resolv-edge-"):
        raise RuntimeError("Configure an absolute EDGE_RESEARCH_DB in a fresh resolv-edge-* directory")
    if path != path.resolve() or path.is_symlink() or not path.parent.is_dir():
        raise RuntimeError("Research database path must be canonical and its parent must exist")
    if os.environ.get("TOOLS_MODE") != "mock":
        raise RuntimeError("Research execution requires TOOLS_MODE=mock")
    if os.environ.get("DATABASE_URL") != f"sqlite:///{path}":
        raise RuntimeError("DATABASE_URL must match the explicit research SQLite path")
    return path


_path = research_path()
if _path.exists():
    raise RuntimeError("Research database must be fresh; refusing an existing file")
engine = create_engine(f"sqlite:///{_path}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def init_db():
    research_path()
    from resolv_edge.execution import models  # register the reviewed tables
    Base.metadata.create_all(engine)

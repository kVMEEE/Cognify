"""Durable LangGraph checkpoints scoped by authenticated owner and request."""
import sqlite3
from functools import lru_cache
from .config import settings


@lru_cache(maxsize=1)
def checkpointer():
    from langgraph.checkpoint.sqlite import SqliteSaver
    settings.data_dir.mkdir(parents=True,exist_ok=True)
    connection=sqlite3.connect(str(settings.data_dir/"workflow-checkpoints.sqlite"),check_same_thread=False)
    saver=SqliteSaver(connection)
    saver.setup()
    return saver


def run_config(owner,request_id):
    return {"recursion_limit":40,"configurable":{"thread_id":owner+":"+request_id}}

"""
Shared memory store — agents read/write here to share state within a task run.
Think of it as the whiteboard everyone's looking at during a planning session.
"""

import json
from datetime import datetime
from typing import Any, Optional
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class TaskContext:
    """Everything relevant to the current task, bundled up."""
    task_id: str
    original_query: str
    subtasks: list[dict] = field(default_factory=list)
    results: dict[str, Any] = field(default_factory=dict)
    retrieved_docs: list[dict] = field(default_factory=list)
    generated_code: str = ""
    code_output: str = ""
    critic_feedback: str = ""
    final_output: str = ""
    approved: bool = False
    created_at: datetime = field(default_factory=datetime.utcnow)
    status: str = "pending"  # pending | running | awaiting_approval | done | failed

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "original_query": self.original_query,
            "subtasks": self.subtasks,
            "results": self.results,
            "retrieved_docs": self.retrieved_docs,
            "generated_code": self.generated_code,
            "code_output": self.code_output,
            "critic_feedback": self.critic_feedback,
            "final_output": self.final_output,
            "approved": self.approved,
            "status": self.status,
            "created_at": self.created_at.isoformat(),
        }


class SharedMemory:
    """
    In-memory KV store for agent state. Per-task contexts live here.
    Not persistent across restarts — if you need that, add SQLite or Redis.
    """

    def __init__(self):
        self._store: dict[str, Any] = {}
        self._task_contexts: dict[str, TaskContext] = {}

    # -- generic KV store for agents to stash arbitrary data --

    def set(self, key: str, value: Any, namespace: str = "global") -> None:
        full_key = f"{namespace}:{key}"
        self._store[full_key] = value
        logger.debug(f"Memory set: {full_key}")

    def get(self, key: str, namespace: str = "global", default: Any = None) -> Any:
        full_key = f"{namespace}:{key}"
        return self._store.get(full_key, default)

    def delete(self, key: str, namespace: str = "global") -> None:
        full_key = f"{namespace}:{key}"
        self._store.pop(full_key, None)

    def keys(self, namespace: str = "global") -> list[str]:
        prefix = f"{namespace}:"
        return [k[len(prefix):] for k in self._store if k.startswith(prefix)]

    # -- task context management --

    def create_task_context(self, task_id: str, query: str) -> TaskContext:
        ctx = TaskContext(task_id=task_id, original_query=query)
        self._task_contexts[task_id] = ctx
        logger.info(f"Task context created: {task_id}")
        return ctx

    def get_task_context(self, task_id: str) -> Optional[TaskContext]:
        return self._task_contexts.get(task_id)

    def update_task_context(self, task_id: str, **kwargs) -> TaskContext:
        """Update specific fields on the task context."""
        ctx = self._task_contexts.get(task_id)
        if not ctx:
            raise KeyError(f"No task context found for id: {task_id}")

        for key, value in kwargs.items():
            if hasattr(ctx, key):
                setattr(ctx, key, value)
            else:
                logger.warning(f"TaskContext has no field '{key}' — skipping")

        return ctx

    def list_tasks(self) -> list[str]:
        return list(self._task_contexts.keys())

    def get_all_tasks(self) -> list[dict]:
        return [ctx.to_dict() for ctx in self._task_contexts.values()]

    def clear_task(self, task_id: str) -> None:
        self._task_contexts.pop(task_id, None)
        # also clean up any task-namespaced KV entries
        keys_to_delete = [k for k in self._store if k.startswith(f"{task_id}:")]
        for k in keys_to_delete:
            del self._store[k]

    def dump(self) -> dict:
        """Debug helper — dump everything."""
        return {
            "store": {k: str(v)[:200] for k, v in self._store.items()},
            "tasks": {tid: ctx.to_dict() for tid, ctx in self._task_contexts.items()},
        }

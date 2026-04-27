"""
Tests for the orchestrator — the thing that makes all the agents play nicely together.
"""

import asyncio
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from core.message_bus import MessageBus, MessageType, Message
from core.memory import SharedMemory
from core.orchestrator import Orchestrator


# ---- fixtures ----

@pytest.fixture
def bus():
    return MessageBus()


@pytest.fixture
def memory():
    return SharedMemory()


@pytest.fixture
def orchestrator(bus, memory):
    return Orchestrator(bus, memory)


def make_mock_agent(return_value: str = "mock result"):
    """Returns an async mock agent."""
    agent = MagicMock()
    agent.run = AsyncMock(return_value=return_value)
    return agent


# ---- tests ----

class TestOrchestrator:

    def test_register_agent(self, orchestrator):
        mock_agent = make_mock_agent()
        orchestrator.register_agent("test_agent", mock_agent)
        assert "test_agent" in orchestrator.agents

    @pytest.mark.asyncio
    async def test_run_creates_task_context(self, orchestrator, memory):
        # register minimal agents
        orchestrator.register_agent("planner", make_mock_agent('{"subtasks": [], "analysis": "test", "estimated_complexity": "low"}'))
        orchestrator.register_agent("researcher", make_mock_agent("Research done."))
        orchestrator.register_agent("critic", make_mock_agent("Looks good."))
        orchestrator.register_agent("executor", make_mock_agent("Final answer."))

        ctx = await orchestrator.run("Test query", task_id="test01", human_in_loop=False)

        assert ctx is not None
        assert ctx.task_id == "test01"
        assert ctx.original_query == "Test query"
        assert ctx.status == "done"

    @pytest.mark.asyncio
    async def test_run_skips_missing_agents(self, orchestrator, memory):
        """Orchestrator should handle missing optional agents gracefully."""
        orchestrator.register_agent("planner", make_mock_agent('{"subtasks": [], "analysis": "x", "estimated_complexity": "low"}'))
        # no researcher, coder, critic, executor registered
        orchestrator.register_agent("researcher", make_mock_agent("research"))
        orchestrator.register_agent("critic", make_mock_agent("critique"))
        orchestrator.register_agent("executor", make_mock_agent("final"))

        # should not raise even if coder isn't registered
        ctx = await orchestrator.run("Test query without coder", task_id="test02", human_in_loop=False)
        assert ctx.status == "done"

    @pytest.mark.asyncio
    async def test_run_handles_agent_failure(self, orchestrator, memory):
        failing_agent = MagicMock()
        failing_agent.run = AsyncMock(side_effect=RuntimeError("Agent exploded"))

        orchestrator.register_agent("planner", failing_agent)

        with pytest.raises(RuntimeError, match="Agent exploded"):
            await orchestrator.run("Test query", task_id="test03", human_in_loop=False)

        ctx = memory.get_task_context("test03")
        assert ctx.status == "failed"

    @pytest.mark.asyncio
    async def test_human_approval_approve_path(self, orchestrator, memory):
        orchestrator.register_agent("planner", make_mock_agent('{"subtasks": [], "analysis": "x", "estimated_complexity": "low"}'))
        orchestrator.register_agent("researcher", make_mock_agent("research"))
        orchestrator.register_agent("critic", make_mock_agent("looks fine"))
        orchestrator.register_agent("executor", make_mock_agent("final output"))

        async def auto_approve():
            """Simulates the UI approving after a short delay."""
            await asyncio.sleep(0.1)
            await orchestrator.approve_task("test04")

        # run both concurrently
        task = asyncio.create_task(
            orchestrator.run("Test with approval", task_id="test04", human_in_loop=True)
        )
        approve_task = asyncio.create_task(auto_approve())

        ctx = await task
        await approve_task

        assert ctx.status == "done"
        assert ctx.approved is True

    @pytest.mark.asyncio
    async def test_human_approval_reject_path(self, orchestrator, memory):
        orchestrator.register_agent("planner", make_mock_agent('{"subtasks": [], "analysis": "x", "estimated_complexity": "low"}'))
        orchestrator.register_agent("researcher", make_mock_agent("research"))
        orchestrator.register_agent("critic", make_mock_agent("issues found"))
        orchestrator.register_agent("executor", make_mock_agent("final"))

        async def auto_reject():
            await asyncio.sleep(0.1)
            await orchestrator.reject_task("test05")

        task = asyncio.create_task(
            orchestrator.run("Test rejection", task_id="test05", human_in_loop=True)
        )
        reject_task = asyncio.create_task(auto_reject())

        ctx = await task
        await reject_task

        assert ctx.status == "rejected"


class TestMessageBus:

    @pytest.mark.asyncio
    async def test_publish_and_subscribe(self, bus):
        received = []

        async def handler(msg: Message):
            received.append(msg)

        bus.subscribe("test_agent", handler, [MessageType.STATUS])

        await bus.publish(Message(
            type=MessageType.STATUS,
            sender="orchestrator",
            content="test message",
        ))

        assert len(received) == 1
        assert received[0].content == "test message"

    @pytest.mark.asyncio
    async def test_directed_message_only_reaches_recipient(self, bus):
        received_a = []
        received_b = []

        async def handler_a(msg):
            received_a.append(msg)

        async def handler_b(msg):
            received_b.append(msg)

        bus.subscribe("agent_a", handler_a, [MessageType.RESULT])
        bus.subscribe("agent_b", handler_b, [MessageType.RESULT])

        await bus.publish(Message(
            type=MessageType.RESULT,
            sender="orchestrator",
            content="for agent_a only",
            recipient="agent_a",
        ))

        assert len(received_a) == 1
        assert len(received_b) == 0

    def test_history_stored(self, bus):
        async def run():
            await bus.publish(Message(type=MessageType.LOG, sender="test", content="msg1"))
            await bus.publish(Message(type=MessageType.LOG, sender="test", content="msg2"))

        asyncio.get_event_loop().run_until_complete(run())
        assert bus.message_count == 2

    def test_history_filter_by_type(self, bus):
        async def run():
            await bus.publish(Message(type=MessageType.LOG, sender="a", content="log"))
            await bus.publish(Message(type=MessageType.ERROR, sender="a", content="error"))

        asyncio.get_event_loop().run_until_complete(run())

        logs = bus.get_history(message_type=MessageType.LOG)
        errors = bus.get_history(message_type=MessageType.ERROR)

        assert len(logs) == 1
        assert len(errors) == 1

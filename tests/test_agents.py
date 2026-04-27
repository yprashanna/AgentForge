"""
Tests for the agent implementations.
Uses mocked LLM clients so we don't burn through free API quota during CI.
"""

import asyncio
import json
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from core.message_bus import MessageBus, MessageType
from core.memory import SharedMemory
from agents.planner import PlannerAgent
from agents.researcher import ResearcherAgent
from agents.coder import CoderAgent
from agents.critic import CriticAgent
from agents.executor import ExecutorAgent


# ---- fixtures ----

@pytest.fixture
def bus():
    return MessageBus()


@pytest.fixture
def memory():
    return SharedMemory()


@pytest.fixture
def mock_llm():
    """Mock LLM that returns a canned response."""
    llm = MagicMock()
    return llm


# ---- planner tests ----

class TestPlannerAgent:

    @pytest.mark.asyncio
    async def test_plan_parses_valid_json(self, bus, memory):
        valid_plan = {
            "analysis": "Test analysis",
            "subtasks": [
                {"id": "1", "description": "Research X", "agent": "researcher", "depends_on": [], "priority": "high"}
            ],
            "estimated_complexity": "low",
        }

        with patch("agents.planner.get_llm") as mock_factory:
            mock_llm = MagicMock()
            mock_llm.complete.return_value = json.dumps(valid_plan)
            mock_factory.return_value = mock_llm

            planner = PlannerAgent(bus, memory)
            memory.create_task_context("t1", "Test query")
            result = await planner.run("t1", "Test query")

        parsed = json.loads(result)
        assert "subtasks" in parsed
        assert len(parsed["subtasks"]) == 1

        ctx = memory.get_task_context("t1")
        assert len(ctx.subtasks) == 1

    @pytest.mark.asyncio
    async def test_plan_handles_markdown_wrapped_json(self, bus, memory):
        valid_plan = json.dumps({
            "analysis": "x",
            "subtasks": [{"id": "1", "description": "do thing", "agent": "researcher", "depends_on": [], "priority": "high"}],
            "estimated_complexity": "low",
        })
        wrapped = f"```json\n{valid_plan}\n```"

        with patch("agents.planner.get_llm") as mock_factory:
            mock_llm = MagicMock()
            mock_llm.complete.return_value = wrapped
            mock_factory.return_value = mock_llm

            planner = PlannerAgent(bus, memory)
            memory.create_task_context("t2", "test")
            result = await planner.run("t2", "test")

        parsed = json.loads(result)
        assert "subtasks" in parsed

    @pytest.mark.asyncio
    async def test_plan_falls_back_on_bad_json(self, bus, memory):
        with patch("agents.planner.get_llm") as mock_factory:
            mock_llm = MagicMock()
            mock_llm.complete.return_value = "this is not json at all lol"
            mock_factory.return_value = mock_llm

            planner = PlannerAgent(bus, memory)
            memory.create_task_context("t3", "test")
            result = await planner.run("t3", "test")

        parsed = json.loads(result)
        # fallback plan should still have subtasks
        assert "subtasks" in parsed
        assert len(parsed["subtasks"]) >= 1


# ---- researcher tests ----

class TestResearcherAgent:

    @pytest.mark.asyncio
    async def test_researcher_without_retriever(self, bus, memory):
        with patch("agents.researcher.get_llm") as mock_factory:
            mock_llm = MagicMock()
            mock_llm.complete.return_value = "Here are my research findings..."
            mock_factory.return_value = mock_llm

            researcher = ResearcherAgent(bus, memory, retriever=None)
            memory.create_task_context("t4", "What is ML?")
            result = await researcher.run("t4", "What is ML?")

        assert len(result) > 0
        ctx = memory.get_task_context("t4")
        assert ctx.results.get("researcher") == result

    @pytest.mark.asyncio
    async def test_researcher_with_retriever(self, bus, memory):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {"text": "ML is machine learning", "metadata": {"source": "test.pdf"}, "score": 0.9}
        ]

        with patch("agents.researcher.get_llm") as mock_factory:
            mock_llm = MagicMock()
            mock_llm.complete.return_value = "Research synthesis using documents"
            mock_factory.return_value = mock_llm

            researcher = ResearcherAgent(bus, memory, retriever=mock_retriever)
            memory.create_task_context("t5", "What is ML?")
            result = await researcher.run("t5", "What is ML?")

        mock_retriever.retrieve.assert_called_once()
        assert "Research synthesis" in result


# ---- coder tests ----

class TestCoderAgent:

    @pytest.mark.asyncio
    async def test_coder_extracts_and_runs_safe_code(self, bus, memory):
        code_response = "```python\nprint('hello world')\n```\nThis prints hello world."

        with patch("agents.coder.get_llm") as mock_factory:
            mock_llm = MagicMock()
            mock_llm.complete.return_value = code_response
            mock_factory.return_value = mock_llm

            coder = CoderAgent(bus, memory)
            memory.create_task_context("t6", "print hello world")
            result = await coder.run("t6", "print hello world")

        assert "hello world" in result

    def test_safety_check_blocks_os_import(self, bus, memory):
        with patch("agents.coder.get_llm"):
            coder = CoderAgent(bus, memory)

        safe, reason = coder._is_safe("import os\nos.system('rm -rf /')")
        assert not safe
        assert "os" in reason

    def test_safety_check_blocks_exec(self, bus, memory):
        with patch("agents.coder.get_llm"):
            coder = CoderAgent(bus, memory)

        safe, reason = coder._is_safe("exec('print(1)')")
        assert not safe
        assert "exec" in reason

    def test_safety_check_allows_clean_code(self, bus, memory):
        with patch("agents.coder.get_llm"):
            coder = CoderAgent(bus, memory)

        code = "x = [i**2 for i in range(10)]\nprint(sum(x))"
        safe, reason = coder._is_safe(code)
        assert safe


# ---- critic tests ----

class TestCriticAgent:

    @pytest.mark.asyncio
    async def test_critic_evaluates_output(self, bus, memory):
        with patch("agents.critic.get_llm") as mock_factory, \
             patch("agents.critic.HallucinationDetector") as mock_detector_cls:

            mock_llm = MagicMock()
            mock_llm.complete.return_value = "## Quality Assessment\n[Good]\n## Issues Found\nNone"
            mock_factory.return_value = mock_llm

            mock_detector_cls.return_value = MagicMock()

            critic = CriticAgent(bus, memory)
            memory.create_task_context("t7", "Test query")
            memory.update_task_context("t7", results={"researcher": "Some research text"})

            result = await critic.run("t7", "evaluate this")

        assert "Quality Assessment" in result
        ctx = memory.get_task_context("t7")
        assert ctx.critic_feedback == result


# ---- executor tests ----

class TestExecutorAgent:

    @pytest.mark.asyncio
    async def test_executor_produces_output(self, bus, memory):
        with patch("agents.executor.get_llm") as mock_factory:
            mock_llm = MagicMock()
            mock_llm.complete.return_value = "# Final Report\n\nHere is the complete analysis..."
            mock_factory.return_value = mock_llm

            executor = ExecutorAgent(bus, memory)
            memory.create_task_context("t8", "Test")
            result = await executor.run("t8", "compile the final output")

        assert len(result) > 0
        ctx = memory.get_task_context("t8")
        assert ctx.final_output == result

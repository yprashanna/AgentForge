"""
Planner agent — takes a big messy query and breaks it into actionable subtasks.
The quality of everything downstream depends on this agent doing its job well.
"""

import json
import re
from typing import Optional
from loguru import logger

from llm import get_llm
from core.message_bus import MessageBus, Message, MessageType
from core.memory import SharedMemory


PLANNER_SYSTEM_PROMPT = """You are a task planning expert. Your job is to break down complex queries 
into clear, executable subtasks for a team of specialized AI agents.

Your output MUST be valid JSON in this exact format:
{
  "analysis": "Brief analysis of what the task requires",
  "subtasks": [
    {
      "id": "1",
      "description": "Clear description of what needs to be done",
      "agent": "researcher|coder|executor",
      "depends_on": [],
      "priority": "high|medium|low"
    }
  ],
  "estimated_complexity": "low|medium|high"
}

Be specific. Vague subtasks lead to bad results. Max 6 subtasks — keep it focused."""


class PlannerAgent:
    """Breaks the user's query into structured subtasks."""

    def __init__(self, message_bus: MessageBus, memory: SharedMemory):
        self.bus = message_bus
        self.memory = memory
        self.llm = get_llm()
        self.name = "planner"

    async def run(self, task_id: str, input_text: str) -> str:
        """
        Takes the raw query, returns a JSON plan, stores subtasks in memory.
        If the LLM returns garbage JSON, we have a fallback parser.
        """
        logger.info(f"[Planner] Planning task {task_id}")

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content=f"Analyzing query and creating execution plan...",
            metadata={"task_id": task_id},
        ))

        prompt = f"""Break down this query into subtasks:

Query: {input_text}

Return ONLY the JSON object, no markdown, no explanation."""

        try:
            response = self.llm.complete(
                prompt=prompt,
                system_prompt=PLANNER_SYSTEM_PROMPT,
                temperature=0.3,  # low temp for structured output
                max_tokens=1024,
            )

            plan = self._parse_plan(response)

        except Exception as e:
            logger.error(f"[Planner] LLM call failed: {e}")
            # fallback plan — better than crashing
            plan = self._make_fallback_plan(input_text)

        # store subtasks in shared memory
        self.memory.update_task_context(
            task_id,
            subtasks=plan.get("subtasks", []),
            results={**self.memory.get_task_context(task_id).results, "planner": json.dumps(plan)},
        )

        summary = f"Created {len(plan.get('subtasks', []))} subtasks (complexity: {plan.get('estimated_complexity', 'unknown')})"
        logger.info(f"[Planner] {summary}")

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content=summary,
            metadata={"task_id": task_id, "plan": plan},
        ))

        return json.dumps(plan)

    def _parse_plan(self, response: str) -> dict:
        """Try to extract valid JSON from LLM output. LLMs love wrapping JSON in markdown."""
        # strip markdown code fences if present
        cleaned = re.sub(r"```(?:json)?", "", response).strip().rstrip("```").strip()

        # find the first { and last } — handles cases where the LLM adds preamble text
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start >= 0 and end > start:
            cleaned = cleaned[start:end]

        plan = json.loads(cleaned)

        # validate structure
        if "subtasks" not in plan:
            raise ValueError("Plan missing 'subtasks' field")

        return plan

    def _make_fallback_plan(self, query: str) -> dict:
        """When parsing fails, create a simple 2-step plan. Not ideal but keeps things moving."""
        logger.warning("[Planner] Using fallback plan — LLM output wasn't valid JSON")
        return {
            "analysis": f"Direct response to: {query[:100]}",
            "subtasks": [
                {
                    "id": "1",
                    "description": f"Research and gather information about: {query}",
                    "agent": "researcher",
                    "depends_on": [],
                    "priority": "high",
                },
                {
                    "id": "2",
                    "description": "Compile and format the final response",
                    "agent": "executor",
                    "depends_on": ["1"],
                    "priority": "high",
                },
            ],
            "estimated_complexity": "medium",
        }

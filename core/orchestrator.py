"""
Orchestrator — the conductor. Kicks off agents in the right order,
passes results around, handles the human-in-loop approval gate.
"""

import asyncio
import os
import uuid
from typing import Optional, AsyncGenerator
from loguru import logger

from .message_bus import MessageBus, Message, MessageType
from .memory import SharedMemory, TaskContext


class Orchestrator:
    """
    Coordinates the full agent pipeline:
      Planner → Researcher → Coder (optional) → Critic → Executor
    
    All communication goes through the MessageBus.
    State lives in SharedMemory.
    """

    def __init__(self, message_bus: MessageBus, memory: SharedMemory):
        self.bus = message_bus
        self.memory = memory
        self.agents: dict = {}

        # approval events — used for the human-in-loop gate
        self._approval_events: dict[str, asyncio.Event] = {}
        self._approval_results: dict[str, bool] = {}

        # subscribe to approval responses
        self.bus.subscribe(
            "orchestrator",
            self._handle_approval_response,
            [MessageType.APPROVAL_RESPONSE],
        )

    def register_agent(self, name: str, agent) -> None:
        self.agents[name] = agent
        logger.info(f"Registered agent: {name}")

    async def run(
        self,
        query: str,
        task_id: Optional[str] = None,
        human_in_loop: Optional[bool] = None,
    ) -> TaskContext:
        """
        Main entry point. Returns the completed TaskContext.
        Raises on unrecoverable errors.
        """
        task_id = task_id or str(uuid.uuid4())[:8]
        human_approval = human_in_loop if human_in_loop is not None else (
            os.getenv("HUMAN_IN_LOOP", "true").lower() == "true"
        )

        logger.info(f"Starting task {task_id}: {query[:80]}...")

        ctx = self.memory.create_task_context(task_id, query)
        self.memory.update_task_context(task_id, status="running")

        await self.bus.publish(Message(
            type=MessageType.STATUS,
            sender="orchestrator",
            content=f"Task {task_id} started",
            metadata={"task_id": task_id},
        ))

        try:
            # Step 1: Plan
            await self._run_agent("planner", task_id, query)
            ctx = self.memory.get_task_context(task_id)

            # Step 2: Research (uses RAG if docs are available)
            research_prompt = self._build_research_prompt(ctx)
            await self._run_agent("researcher", task_id, research_prompt)

            # Step 3: Code if any subtask requires it
            ctx = self.memory.get_task_context(task_id)
            needs_code = any(
                "code" in str(st).lower() or "execute" in str(st).lower() or "compute" in str(st).lower()
                for st in ctx.subtasks
            )
            if needs_code and "coder" in self.agents:
                await self._run_agent("coder", task_id, self._build_code_prompt(ctx))

            # Step 4: Critic — always runs, even if there's nothing to criticize
            await self._run_agent("critic", task_id, self._build_critic_prompt(ctx))

            # Step 5: Human approval gate (optional)
            if human_approval:
                ctx = self.memory.get_task_context(task_id)
                approved = await self._request_approval(task_id, ctx)
                if not approved:
                    self.memory.update_task_context(task_id, status="rejected")
                    await self.bus.publish(Message(
                        type=MessageType.STATUS,
                        sender="orchestrator",
                        content="Task rejected by human reviewer",
                        metadata={"task_id": task_id},
                    ))
                    return self.memory.get_task_context(task_id)

            # Step 6: Execute — compile the final output
            await self._run_agent("executor", task_id, self._build_executor_prompt(ctx))

            self.memory.update_task_context(task_id, status="done")
            await self.bus.publish(Message(
                type=MessageType.STATUS,
                sender="orchestrator",
                content="Task completed successfully",
                metadata={"task_id": task_id},
            ))

        except Exception as e:
            logger.error(f"Task {task_id} failed: {e}")
            self.memory.update_task_context(task_id, status="failed")
            await self.bus.publish(Message(
                type=MessageType.ERROR,
                sender="orchestrator",
                content=str(e),
                metadata={"task_id": task_id},
            ))
            raise

        return self.memory.get_task_context(task_id)

    async def _run_agent(self, agent_name: str, task_id: str, input_text: str) -> None:
        """Run a single agent and wait for its result."""
        if agent_name not in self.agents:
            logger.warning(f"Agent '{agent_name}' not registered — skipping")
            return

        agent = self.agents[agent_name]
        logger.info(f"Running agent: {agent_name} for task {task_id}")

        await self.bus.publish(Message(
            type=MessageType.STATUS,
            sender="orchestrator",
            content=f"Running {agent_name}...",
            metadata={"task_id": task_id, "agent": agent_name},
        ))

        # agents are async — run them directly
        result = await agent.run(task_id=task_id, input_text=input_text)

        await self.bus.publish(Message(
            type=MessageType.RESULT,
            sender=agent_name,
            content=result,
            metadata={"task_id": task_id},
        ))

    async def _request_approval(self, task_id: str, ctx: TaskContext) -> bool:
        """
        Block until the human approves or rejects.
        The UI calls approve_task() / reject_task() which resolve the event.
        Times out after 5 minutes — auto-approves on timeout (configurable).
        """
        event = asyncio.Event()
        self._approval_events[task_id] = event
        self._approval_results[task_id] = False  # default reject

        ctx_snapshot = ctx.to_dict()
        await self.bus.publish(Message(
            type=MessageType.APPROVAL_REQUEST,
            sender="orchestrator",
            content={
                "task_id": task_id,
                "summary": ctx.results.get("executor", ctx.results.get("critic", "Review pending")),
                "critic_feedback": ctx.critic_feedback,
                "context": ctx_snapshot,
            },
            metadata={"task_id": task_id},
        ))

        logger.info(f"Waiting for human approval on task {task_id}...")
        try:
            await asyncio.wait_for(event.wait(), timeout=300)  # 5 min timeout
        except asyncio.TimeoutError:
            logger.warning(f"Approval timeout for {task_id} — auto-approving")
            return True

        return self._approval_results.get(task_id, False)

    async def approve_task(self, task_id: str) -> None:
        """Called by the UI/API when user clicks approve."""
        self._approval_results[task_id] = True
        if task_id in self._approval_events:
            self._approval_events[task_id].set()
            self.memory.update_task_context(task_id, approved=True)

    async def reject_task(self, task_id: str) -> None:
        """Called by the UI/API when user clicks reject."""
        self._approval_results[task_id] = False
        if task_id in self._approval_events:
            self._approval_events[task_id].set()

    async def _handle_approval_response(self, message: Message) -> None:
        """Handle approval/rejection messages from the bus."""
        data = message.content
        task_id = data.get("task_id")
        approved = data.get("approved", False)

        if task_id in self._approval_events:
            self._approval_results[task_id] = approved
            self._approval_events[task_id].set()

    def _build_research_prompt(self, ctx: TaskContext) -> str:
        subtasks_text = "\n".join(
            f"- {st.get('description', st)}" if isinstance(st, dict) else f"- {st}"
            for st in ctx.subtasks
        )
        return (
            f"Original query: {ctx.original_query}\n\n"
            f"Subtasks to research:\n{subtasks_text}\n\n"
            "Retrieve relevant information and synthesize findings."
        )

    def _build_code_prompt(self, ctx: TaskContext) -> str:
        research = ctx.results.get("researcher", "No research available")
        return (
            f"Task: {ctx.original_query}\n\n"
            f"Research findings:\n{research}\n\n"
            "Write and execute Python code if needed to complete the task. "
            "If no code is needed, explain why."
        )

    def _build_critic_prompt(self, ctx: TaskContext) -> str:
        research = ctx.results.get("researcher", "")
        code_out = ctx.code_output or "No code was run."
        return (
            f"Original query: {ctx.original_query}\n\n"
            f"Research findings:\n{research}\n\n"
            f"Code output:\n{code_out}\n\n"
            "Evaluate the quality and accuracy of these findings. "
            "Flag any hallucinations, unsupported claims, or gaps."
        )

    def _build_executor_prompt(self, ctx: TaskContext) -> str:
        research = ctx.results.get("researcher", "")
        code_out = ctx.code_output or ""
        feedback = ctx.critic_feedback or "No critical feedback."
        return (
            f"Original query: {ctx.original_query}\n\n"
            f"Research:\n{research}\n\n"
            f"Code output:\n{code_out}\n\n"
            f"Critic feedback:\n{feedback}\n\n"
            "Compile a final, polished response. Address any critic feedback. "
            "Include citations where relevant."
        )

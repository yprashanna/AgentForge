"""
Executor agent — the final step. Takes everything the other agents produced
and writes a clean, polished, publication-ready response.
"""

from loguru import logger

from llm import get_llm
from core.message_bus import MessageBus, Message, MessageType
from core.memory import SharedMemory
from guardrails.output_validator import OutputValidator


EXECUTOR_SYSTEM_PROMPT = """You are a professional technical writer and synthesizer.

Your job is to take research findings, code outputs, and critic feedback,
and produce a final, polished response that directly answers the user's query.

Guidelines:
- Lead with the most important information
- Structure with clear headings when the content warrants it
- Include citations in [Source: X] format where applicable
- Address any issues flagged by the critic
- Be comprehensive but not padded — don't repeat yourself
- If code was generated and executed, show the relevant output clearly
- End with a brief summary of confidence level and any caveats

Write as if you're presenting to a knowledgeable colleague who wants the facts, not fluff."""


class ExecutorAgent:
    """Compiles the final output from all agent results."""

    def __init__(self, message_bus: MessageBus, memory: SharedMemory):
        self.bus = message_bus
        self.memory = memory
        self.llm = get_llm()
        self.name = "executor"
        self.validator = OutputValidator()

    async def run(self, task_id: str, input_text: str) -> str:
        logger.info(f"[Executor] Compiling final output for task {task_id}")

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content="Compiling final response...",
            metadata={"task_id": task_id},
        ))

        try:
            final_output = self.llm.complete(
                prompt=input_text,
                system_prompt=EXECUTOR_SYSTEM_PROMPT,
                temperature=0.5,
                max_tokens=3000,
            )
        except Exception as e:
            logger.error(f"[Executor] LLM failed: {e}")
            # pull together whatever we have — better than nothing
            ctx = self.memory.get_task_context(task_id)
            final_output = self._emergency_compile(ctx)

        # run a quick validation pass
        validation = self.validator.validate(final_output)
        if not validation["passed"]:
            logger.warning(f"[Executor] Output validation issues: {validation['issues']}")
            # add a note to the output but don't block — the human approval step handles this
            issues_note = "\n\n---\n*Note: Automated validator flagged: " + ", ".join(validation["issues"]) + "*"
            final_output += issues_note

        # store final output
        ctx = self.memory.get_task_context(task_id)
        updated_results = {**ctx.results, "executor": final_output}
        self.memory.update_task_context(
            task_id,
            final_output=final_output,
            results=updated_results,
        )

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content=f"Final output ready ({len(final_output)} chars)",
            metadata={"task_id": task_id},
        ))

        logger.info(f"[Executor] Done")
        return final_output

    def _emergency_compile(self, ctx) -> str:
        """Last resort — stitch together whatever results we have."""
        parts = ["# Response\n\n*Note: Final synthesis failed — showing raw agent outputs.*\n"]

        if ctx.results.get("researcher"):
            parts.append(f"## Research Findings\n\n{ctx.results['researcher']}\n")
        if ctx.results.get("coder"):
            parts.append(f"## Code Output\n\n{ctx.results['coder']}\n")
        if ctx.critic_feedback:
            parts.append(f"## Critic Notes\n\n{ctx.critic_feedback}\n")

        return "\n".join(parts) if len(parts) > 1 else "Unable to generate a response. Please try again."

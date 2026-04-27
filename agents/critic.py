"""
Critic agent — evaluates output quality, flags hallucinations, and identifies gaps.
The whole point of having this is to catch the stuff the other agents get wrong.
"""

from loguru import logger

from llm import get_llm
from core.message_bus import MessageBus, Message, MessageType
from core.memory import SharedMemory
from guardrails.hallucination_detector import HallucinationDetector


CRITIC_SYSTEM_PROMPT = """You are a rigorous quality evaluator and fact-checker for AI-generated content.

Analyze the provided research/output and evaluate:

1. **Accuracy**: Are claims supported by the provided context? Flag anything that looks like a hallucination.
2. **Completeness**: Does the response fully address the original query?
3. **Coherence**: Is the reasoning logical and well-structured?
4. **Source quality**: Are citations appropriate and traceable?
5. **Gaps**: What's missing or should be flagged for uncertainty?

Your response format:
## Quality Assessment
[Overall quality: Excellent / Good / Fair / Poor]

## Issues Found
- [List specific problems, or "None identified"]

## Hallucination Risk
[Low / Medium / High] — [brief explanation]

## Recommendations
[Specific improvements the executor should address]

## Confidence Score
[0-100] — [reasoning]

Be strict but fair. Nitpicking word choice is not useful. Focus on substantive issues."""


class CriticAgent:
    """
    Evaluates research quality and flags potential hallucinations.
    Works with the HallucinationDetector for NLI-based checks.
    """

    def __init__(self, message_bus: MessageBus, memory: SharedMemory):
        self.bus = message_bus
        self.memory = memory
        self.llm = get_llm()
        self.name = "critic"

        # hallucination detector — uses a local NLI model, no API needed
        try:
            self.detector = HallucinationDetector()
        except Exception as e:
            logger.warning(f"[Critic] HallucinationDetector init failed: {e} — will skip NLI checks")
            self.detector = None

    async def run(self, task_id: str, input_text: str) -> str:
        logger.info(f"[Critic] Evaluating task {task_id}")

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content="Evaluating research quality and checking for issues...",
            metadata={"task_id": task_id},
        ))

        ctx = self.memory.get_task_context(task_id)

        # run NLI-based hallucination check on the research output
        nli_report = ""
        if self.detector and ctx.results.get("researcher"):
            research_text = ctx.results["researcher"]
            retrieved_docs = ctx.retrieved_docs

            if retrieved_docs:
                try:
                    nli_result = self.detector.check(
                        claim=research_text[:1000],  # check the first 1k chars — NLI has limits
                        premises=[d.get("text", "") for d in retrieved_docs[:3]],
                    )
                    nli_report = f"\n\n**NLI Consistency Check**: {nli_result}"
                except Exception as e:
                    logger.warning(f"[Critic] NLI check failed: {e}")

        # LLM-based critique
        try:
            critique = self.llm.complete(
                prompt=input_text + nli_report,
                system_prompt=CRITIC_SYSTEM_PROMPT,
                temperature=0.3,
                max_tokens=1024,
            )
        except Exception as e:
            logger.error(f"[Critic] LLM failed: {e}")
            critique = f"Critique failed: {e}\n\nSkipping critic review — proceeding with unreviewed output."

        # store the feedback
        updated_results = {**ctx.results, "critic": critique}
        self.memory.update_task_context(
            task_id,
            critic_feedback=critique,
            results=updated_results,
        )

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content="Evaluation complete",
            metadata={"task_id": task_id},
        ))

        logger.info(f"[Critic] Done — {len(critique)} chars")
        return critique

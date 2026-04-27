"""
Researcher agent — retrieves relevant context from the vector store and
synthesizes findings. This is where RAG actually earns its keep.
"""

from typing import Optional
from loguru import logger

from llm import get_llm
from core.message_bus import MessageBus, Message, MessageType
from core.memory import SharedMemory


RESEARCHER_SYSTEM_PROMPT = """You are a meticulous research analyst. Your job is to:
1. Synthesize information from provided document excerpts
2. Answer the research questions thoroughly with evidence
3. Clearly cite your sources (e.g., [Source: document_name, page X])
4. Flag when information is uncertain or when you're inferring vs citing
5. Note gaps in the available information

Be thorough but don't pad — quality over length."""


class ResearcherAgent:
    """
    Retrieves relevant chunks from the FAISS index and synthesizes findings.
    If no documents are uploaded, falls back to the LLM's built-in knowledge
    (with a disclaimer, since that's technically not RAG anymore).
    """

    def __init__(self, message_bus: MessageBus, memory: SharedMemory, retriever=None):
        self.bus = message_bus
        self.memory = memory
        self.retriever = retriever  # optional — can be None if no docs uploaded
        self.llm = get_llm()
        self.name = "researcher"

    async def run(self, task_id: str, input_text: str) -> str:
        logger.info(f"[Researcher] Starting research for task {task_id}")

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content="Searching knowledge base for relevant information...",
            metadata={"task_id": task_id},
        ))

        # pull relevant docs from vector store if available
        retrieved_chunks = []
        if self.retriever:
            try:
                retrieved_chunks = self.retriever.retrieve(input_text, k=5)
                ctx = self.memory.get_task_context(task_id)
                self.memory.update_task_context(task_id, retrieved_docs=retrieved_chunks)

                await self.bus.publish(Message(
                    type=MessageType.LOG,
                    sender=self.name,
                    content=f"Found {len(retrieved_chunks)} relevant document chunks",
                    metadata={"task_id": task_id},
                ))
            except Exception as e:
                logger.warning(f"[Researcher] Retrieval failed: {e} — falling back to LLM knowledge")

        # build the research prompt
        prompt = self._build_prompt(input_text, retrieved_chunks)

        try:
            result = self.llm.complete(
                prompt=prompt,
                system_prompt=RESEARCHER_SYSTEM_PROMPT,
                temperature=0.4,
                max_tokens=2048,
            )
        except Exception as e:
            logger.error(f"[Researcher] LLM failed: {e}")
            result = f"Research failed: {str(e)}"

        # save to memory
        ctx = self.memory.get_task_context(task_id)
        updated_results = {**ctx.results, "researcher": result}
        self.memory.update_task_context(task_id, results=updated_results)

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content="Research complete",
            metadata={"task_id": task_id},
        ))

        logger.info(f"[Researcher] Done — {len(result)} chars")
        return result

    def _build_prompt(self, query: str, chunks: list[dict]) -> str:
        if not chunks:
            return (
                f"Research question: {query}\n\n"
                "Note: No documents were provided. Answer based on your training knowledge. "
                "Clearly indicate this is from general knowledge, not from uploaded documents."
            )

        # format retrieved chunks for the prompt
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("metadata", {}).get("source", f"Document {i}")
            page = chunk.get("metadata", {}).get("page", "")
            page_str = f", page {page}" if page else ""
            text = chunk.get("text", chunk.get("content", ""))
            context_parts.append(f"[Source {i}: {source}{page_str}]\n{text}")

        context_text = "\n\n---\n\n".join(context_parts)

        return (
            f"Research question: {query}\n\n"
            f"Relevant document excerpts:\n\n{context_text}\n\n"
            "Based on the above excerpts, provide a thorough, well-cited research synthesis. "
            "Reference sources by their [Source N] labels."
        )

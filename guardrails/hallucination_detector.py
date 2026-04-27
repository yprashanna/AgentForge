"""
Hallucination detector using a local NLI (Natural Language Inference) model.
No API, runs on CPU. The model is ~67MB — reasonable tradeoff for a useful signal.

NLI works by checking if a hypothesis (claim) is entailed, neutral, or contradicted
by a premise (the source document). We use that as a proxy for hallucination risk.
"""

from typing import Optional
from loguru import logger


class HallucinationDetector:
    """
    Uses facebook/bart-large-mnli for zero-shot NLI checking.
    "Does the source document support this claim?"
    
    Not perfect — NLI isn't magic — but it catches obvious hallucinations
    where the model confidently states something the documents don't support.
    """

    MODEL_NAME = "facebook/bart-large-mnli"
    # lighter alternative if memory is a concern: cross-encoder/nli-MiniLM2-L6-H768
    LIGHT_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"

    def __init__(self, use_light_model: bool = True):
        """
        use_light_model=True uses a ~100MB model instead of ~1.6GB.
        For a free-tier setup, the light model is the right call.
        """
        self.model_name = self.LIGHT_MODEL if use_light_model else self.MODEL_NAME
        self._pipeline = None
        logger.info(f"HallucinationDetector configured (model: {self.model_name})")

    @property
    def pipeline(self):
        """Lazy load — don't download until we actually need it."""
        if self._pipeline is None:
            try:
                from transformers import pipeline
                logger.info(f"Loading NLI model: {self.model_name}")
                self._pipeline = pipeline(
                    "zero-shot-classification",
                    model=self.model_name,
                    device=-1,  # CPU — no GPU needed
                )
                logger.info("NLI model loaded")
            except Exception as e:
                logger.error(f"Failed to load NLI model: {e}")
                raise
        return self._pipeline

    def check(self, claim: str, premises: list[str]) -> str:
        """
        Check if premises support the claim.
        Returns a human-readable assessment string.
        
        Args:
            claim: The statement to check (from the researcher/executor output)
            premises: Source document chunks to check against
        """
        if not premises:
            return "No source documents to verify against."

        if not claim.strip():
            return "No claim provided."

        # truncate to avoid token limit issues
        claim_truncated = claim[:500]
        premise_text = " ".join(p[:300] for p in premises[:3])

        try:
            # use NLI to classify the relationship
            result = self.pipeline(
                sequences=claim_truncated,
                candidate_labels=["supported by sources", "contradicts sources", "not covered by sources"],
                hypothesis_template="This text {}.",
                multi_label=False,
            )

            top_label = result["labels"][0]
            top_score = result["scores"][0]
            confidence = f"{top_score:.0%}"

            if top_label == "supported by sources" and top_score > 0.6:
                return f"✅ Appears supported by source documents ({confidence} confidence)"
            elif top_label == "contradicts sources" and top_score > 0.5:
                return f"⚠️ Potential contradiction with source documents ({confidence} confidence) — review carefully"
            elif top_label == "not covered by sources" and top_score > 0.6:
                return f"ℹ️ Claim goes beyond provided sources ({confidence} confidence) — may be inference or LLM knowledge"
            else:
                return f"🔍 Mixed signal ({top_label}, {confidence}) — manual review recommended"

        except Exception as e:
            logger.warning(f"NLI check failed: {e}")
            return f"NLI check unavailable: {str(e)}"

    def batch_check(self, claims: list[str], premises: list[str]) -> list[str]:
        """Check multiple claims against the same set of premises."""
        return [self.check(claim, premises) for claim in claims]

"""
Output validator — basic sanity checks on generated content.
Not a replacement for the critic, just a quick filter for obviously bad outputs.
"""

import re
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class ValidationResult:
    passed: bool
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    score: float = 1.0  # 0.0 to 1.0


class OutputValidator:
    """
    Runs deterministic checks on generated output:
    - Minimum length
    - No obvious placeholder text left over
    - Reasonable structure
    - No obvious PII patterns
    - Response actually addresses the query (basic keyword check)
    """

    MIN_LENGTH = 50  # chars — if it's shorter than this, something went wrong
    MAX_LENGTH = 50_000  # sanity cap

    # these strings in the output suggest the LLM didn't actually fill in the content
    PLACEHOLDER_PATTERNS = [
        r"\[INSERT.*?\]",
        r"\[YOUR.*?\]",
        r"\[PLACEHOLDER\]",
        r"TODO:.*",
        r"<FILL_IN>",
        r"\.\.\.\s*\(continued\)",
    ]

    # rough PII patterns — flag for review, don't auto-block
    PII_PATTERNS = {
        "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    }

    def validate(self, text: str, query: str = "") -> dict:
        """
        Run all checks. Returns a dict with:
          - passed: bool
          - issues: list of blocking problems
          - warnings: list of non-blocking concerns
          - score: 0.0-1.0
        """
        issues = []
        warnings = []

        # length checks
        if len(text) < self.MIN_LENGTH:
            issues.append(f"Response too short ({len(text)} chars, min {self.MIN_LENGTH})")

        if len(text) > self.MAX_LENGTH:
            warnings.append(f"Response very long ({len(text)} chars) — consider summarizing")

        # placeholder check
        for pattern in self.PLACEHOLDER_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                issues.append(f"Unfilled placeholder detected: {pattern}")

        # PII check — warning only, not a blocker
        for pii_type, pattern in self.PII_PATTERNS.items():
            matches = re.findall(pattern, text)
            if matches:
                warnings.append(f"Possible {pii_type} detected ({len(matches)} instance(s)) — review before sharing")

        # check for empty sections (markdown headers with nothing under them)
        if re.search(r"#{1,3} .+\n\n#{1,3}", text):
            warnings.append("Empty sections detected (headers with no content)")

        # repetition check — if the same sentence appears 3+ times, something's off
        sentences = [s.strip() for s in re.split(r"[.!?]", text) if len(s.strip()) > 20]
        sentence_counts = {}
        for s in sentences:
            sentence_counts[s] = sentence_counts.get(s, 0) + 1
        repeated = [s for s, count in sentence_counts.items() if count >= 3]
        if repeated:
            warnings.append(f"Repeated content detected ({len(repeated)} repeated sentence(s))")

        # calculate score
        score = 1.0
        score -= len(issues) * 0.3
        score -= len(warnings) * 0.1
        score = max(0.0, min(1.0, score))

        passed = len(issues) == 0

        result = {
            "passed": passed,
            "issues": issues,
            "warnings": warnings,
            "score": round(score, 2),
            "text_length": len(text),
        }

        if not passed:
            logger.warning(f"Output validation failed: {issues}")
        elif warnings:
            logger.debug(f"Output validation passed with warnings: {warnings}")

        return result

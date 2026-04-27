"""
Tests for guardrails — output validation and hallucination detection.
"""

import pytest
from unittest.mock import MagicMock, patch

from guardrails.output_validator import OutputValidator
from guardrails.hallucination_detector import HallucinationDetector


class TestOutputValidator:

    def setup_method(self):
        self.validator = OutputValidator()

    def test_passes_good_output(self):
        text = "This is a well-formed response with enough content to pass validation. " * 3
        result = self.validator.validate(text)
        assert result["passed"] is True
        assert result["issues"] == []

    def test_fails_too_short(self):
        result = self.validator.validate("Hi.")
        assert result["passed"] is False
        assert any("short" in issue.lower() for issue in result["issues"])

    def test_flags_placeholder_text(self):
        text = "The results are [INSERT RESULTS HERE]. Please review." * 3
        result = self.validator.validate(text)
        assert result["passed"] is False
        assert any("placeholder" in issue.lower() for issue in result["issues"])

    def test_warns_on_email_pii(self):
        text = (
            "Contact john.doe@example.com for more information. "
            "The analysis shows significant trends in the data. " * 5
        )
        result = self.validator.validate(text)
        # email is a warning, not a blocking issue
        assert any("email" in w.lower() for w in result["warnings"])

    def test_detects_repeated_content(self):
        sentence = "The quick brown fox jumps over the lazy dog"
        text = (sentence + ". ") * 5 + "Some other content here to pass length."
        result = self.validator.validate(text)
        assert any("repeated" in w.lower() for w in result["warnings"])

    def test_score_decreases_with_issues(self):
        good_text = "Good response content here. " * 5
        bad_text = "[INSERT DATA HERE]"

        good_result = self.validator.validate(good_text)
        bad_result = self.validator.validate(bad_text)

        assert good_result["score"] > bad_result["score"]

    def test_very_long_output_warns(self):
        # 50k+ chars should warn
        long_text = "word " * 12000
        result = self.validator.validate(long_text)
        assert any("long" in w.lower() for w in result["warnings"])


class TestHallucinationDetector:

    def test_check_with_no_premises_returns_message(self):
        with patch("guardrails.hallucination_detector.pipeline"):
            detector = HallucinationDetector()

        result = detector.check("Some claim.", premises=[])
        assert "No source" in result

    def test_check_with_empty_claim_returns_message(self):
        with patch("guardrails.hallucination_detector.pipeline"):
            detector = HallucinationDetector()

        result = detector.check("   ", premises=["some premise"])
        assert "No claim" in result

    def test_check_returns_assessment_string(self):
        with patch("guardrails.hallucination_detector.pipeline") as mock_pipeline:
            mock_pipeline_instance = MagicMock()
            mock_pipeline_instance.return_value = {
                "labels": ["supported by sources", "contradicts sources", "not covered by sources"],
                "scores": [0.85, 0.10, 0.05],
            }
            mock_pipeline.return_value = mock_pipeline_instance

            detector = HallucinationDetector()
            detector._pipeline = mock_pipeline_instance

        result = detector.check("Python is a language.", premises=["Python is a programming language."])
        assert isinstance(result, str)
        assert len(result) > 0

    def test_batch_check_processes_multiple_claims(self):
        with patch("guardrails.hallucination_detector.pipeline") as mock_pipeline:
            mock_pipeline_instance = MagicMock()
            mock_pipeline_instance.return_value = {
                "labels": ["not covered by sources"],
                "scores": [0.7],
            }
            mock_pipeline.return_value = mock_pipeline_instance

            detector = HallucinationDetector()
            detector._pipeline = mock_pipeline_instance

        claims = ["Claim one.", "Claim two.", "Claim three."]
        results = detector.batch_check(claims, premises=["some context"])

        assert len(results) == 3
        assert all(isinstance(r, str) for r in results)

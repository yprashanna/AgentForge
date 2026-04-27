"""
Google Gemini API wrapper — solid backup when Groq's free quota runs out.
Flash model is fast enough for agent work, and the free tier is genuinely usable.
"""

import os
from typing import Optional, Generator
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted, GoogleAPIError


class GeminiClient:
    """Wrapper around google-generativeai SDK with sensible defaults."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY not set. Get a free key at aistudio.google.com (no credit card)"
            )

        self.model_name = model or os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        genai.configure(api_key=self.api_key)

        # safety settings — relax them a bit so the agents can discuss code/security topics
        self.safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
        ]

        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            safety_settings=self.safety_settings,
        )
        logger.info(f"Gemini client ready — using {self.model_name}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        reraise=True,
    )
    def complete(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful AI assistant.",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Basic completion. System prompt gets prepended since Gemini handles it differently."""
        try:
            full_prompt = f"{system_prompt}\n\n{prompt}"
            gen_config = genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            response = self.model.generate_content(full_prompt, generation_config=gen_config)
            return response.text

        except ResourceExhausted:
            logger.warning("Gemini rate limit hit — retrying...")
            raise
        except GoogleAPIError as e:
            logger.error(f"Gemini API error: {e}")
            raise

    def complete_with_history(
        self,
        messages: list[dict],
        system_prompt: str = "You are a helpful AI assistant.",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Multi-turn — converts our internal message format to Gemini's chat format."""
        chat = self.model.start_chat(history=[])

        gen_config = genai.types.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        # Gemini chat works differently — send all previous messages, get response on last
        history_text = f"{system_prompt}\n\n"
        for msg in messages[:-1]:
            role = "Human" if msg["role"] == "user" else "Assistant"
            history_text += f"{role}: {msg['content']}\n\n"

        last_msg = messages[-1]["content"]
        full_prompt = history_text + f"Human: {last_msg}"

        response = self.model.generate_content(full_prompt, generation_config=gen_config)
        return response.text

    def stream(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful AI assistant.",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> Generator[str, None, None]:
        """Streaming response — yields text chunks as they arrive."""
        full_prompt = f"{system_prompt}\n\n{prompt}"
        gen_config = genai.types.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        response = self.model.generate_content(
            full_prompt,
            generation_config=gen_config,
            stream=True,
        )

        for chunk in response:
            if chunk.text:
                yield chunk.text

"""
Coder agent — writes Python code and executes it in a sandboxed subprocess.
Learned the hard way: always cap execution time or someone will accidentally
run an infinite loop and wonder why the server is unresponsive.
"""

import ast
import re
import sys
import subprocess
import tempfile
import os
from loguru import logger

from llm import get_llm
from core.message_bus import MessageBus, Message, MessageType
from core.memory import SharedMemory


CODER_SYSTEM_PROMPT = """You are an expert Python developer. When asked to write code:

1. Write clean, working Python code
2. Include brief inline comments for non-obvious logic
3. Handle errors gracefully with try/except where appropriate
4. Print results clearly — the output of print() is what gets captured
5. Don't import anything that isn't in the standard library or: numpy, pandas, matplotlib, requests

Return your response in this format:
```python
# your code here
```

After the code block, add a brief explanation of what the code does."""


class CoderAgent:
    """Writes and runs Python code. Execution is sandboxed via subprocess with a timeout."""

    # modules that are flat-out not allowed for security
    BLOCKED_IMPORTS = {
        "os", "sys", "subprocess", "shutil", "pathlib",
        "socket", "urllib", "http", "ftplib", "smtplib",
        "pickle", "marshal", "importlib", "__import__",
    }

    def __init__(self, message_bus: MessageBus, memory: SharedMemory):
        self.bus = message_bus
        self.memory = memory
        self.llm = get_llm()
        self.name = "coder"
        self.execution_timeout = 30  # seconds — don't let things run forever

    async def run(self, task_id: str, input_text: str) -> str:
        logger.info(f"[Coder] Starting for task {task_id}")

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content="Writing code to solve the task...",
            metadata={"task_id": task_id},
        ))

        # generate code
        try:
            llm_response = self.llm.complete(
                prompt=input_text,
                system_prompt=CODER_SYSTEM_PROMPT,
                temperature=0.2,  # low temp for code — creativity is the enemy here
                max_tokens=2048,
            )
        except Exception as e:
            logger.error(f"[Coder] LLM failed: {e}")
            return f"Code generation failed: {e}"

        # extract the code block from the response
        code = self._extract_code(llm_response)

        if not code:
            logger.warning("[Coder] No code block found in LLM response")
            ctx = self.memory.get_task_context(task_id)
            self.memory.update_task_context(
                task_id,
                results={**ctx.results, "coder": "No executable code was generated."},
                code_output="No code generated.",
            )
            return llm_response

        # store the generated code
        self.memory.update_task_context(task_id, generated_code=code)

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content=f"Generated {len(code.splitlines())} lines of code — executing...",
            metadata={"task_id": task_id},
        ))

        # safety check before running anything
        safe, reason = self._is_safe(code)
        if not safe:
            output = f"Code execution blocked: {reason}"
            logger.warning(f"[Coder] {output}")
        else:
            output = self._execute(code)

        # save results
        ctx = self.memory.get_task_context(task_id)
        result = f"Generated code:\n```python\n{code}\n```\n\nOutput:\n{output}"
        self.memory.update_task_context(
            task_id,
            code_output=output,
            results={**ctx.results, "coder": result},
        )

        await self.bus.publish(Message(
            type=MessageType.LOG,
            sender=self.name,
            content="Code execution complete",
            metadata={"task_id": task_id, "output_preview": output[:200]},
        ))

        return result

    def _extract_code(self, response: str) -> str:
        """Pull code out of markdown code blocks. Handles triple-backtick with or without language tag."""
        pattern = r"```(?:python)?\n(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)
        if matches:
            return matches[0].strip()

        # fallback: maybe they just wrote code directly without fences
        lines = response.strip().split("\n")
        code_lines = [l for l in lines if not l.startswith("#") or l.startswith("import") or l.startswith("def")]
        return ""  # if we can't parse it, don't run it

    def _is_safe(self, code: str) -> tuple[bool, str]:
        """
        Very basic safety check. Not a real sandbox — don't run this on untrusted user input
        in production without proper containerization.
        """
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"Syntax error: {e}"

        for node in ast.walk(tree):
            # block dangerous imports
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module.split(".")[0]]

                for name in names:
                    if name in self.BLOCKED_IMPORTS:
                        return False, f"Import of '{name}' is not allowed"

            # block exec() and eval() — classic footguns
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in ("exec", "eval", "compile"):
                    return False, f"Use of '{node.func.id}()' is not allowed"

        return True, ""

    def _execute(self, code: str) -> str:
        """Run code in a subprocess with a timeout. Captures stdout + stderr."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, prefix="agentforge_"
        ) as f:
            f.write(code)
            tmp_path = f.name

        try:
            result = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=self.execution_timeout,
                # don't inherit the parent's env — cleaner and safer
                env={
                    "PATH": os.environ.get("PATH", ""),
                    "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
                },
            )

            output = result.stdout.strip()
            if result.returncode != 0:
                stderr = result.stderr.strip()
                output = f"{output}\n\nError (exit {result.returncode}):\n{stderr}".strip()

            return output or "(no output)"

        except subprocess.TimeoutExpired:
            return f"Execution timed out after {self.execution_timeout}s"
        except Exception as e:
            return f"Execution error: {e}"
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass  # don't care if cleanup fails

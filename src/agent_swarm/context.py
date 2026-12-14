"""What an agent's code is given: ``ctx``.

A scientist's agent is a plain function ``def worker(ctx): ...``. The context is its only link
to the infrastructure, and it is deliberately small:

    ctx.name, ctx.role, ctx.index, ctx.group      who this agent is
    ctx.task, ctx.prompt, ctx.params              the scientist's own text and settings
    ctx.shared_dir                                a folder every agent in the run can read and write
    ctx.ask(prompt, ...)                          ask the model; counts against the budget; logged
    ctx.emit(type, **data)                        write an event to the run log
    ctx.time_left(), ctx.should_stop()            when to wind down
    ctx.request_stop()                            ask every agent to stop (for example, target reached)

Agent-to-agent messaging is not here yet. Until it is, ``shared_dir`` is the only thing agents
share.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_swarm.eventlog import EventLog
from agent_swarm.model import Messages, ModelClient, as_messages


class BudgetExceeded(Exception):
    """The run's time, call or token budget is used up. An agent normally lets this end its function."""


@dataclass
class Limits:
    """Counters and the stop flag shared by all agent processes of one run."""

    deadline: float                    # wall-clock time (time.time()) when the run's time budget ends
    calls: Any                         # multiprocessing.Value, model calls started so far
    tokens: Any                        # multiprocessing.Value, tokens used so far (input + output)
    stop: Any                          # multiprocessing.Event
    max_calls: int | None = None
    max_tokens: int | None = None

    def exhausted(self) -> str | None:
        """Name of the budget that is used up, or None. Does not change any counter."""
        if time.time() >= self.deadline:
            return "time"
        if self.max_calls is not None and self.calls.value >= self.max_calls:
            return "llm calls"
        if self.max_tokens is not None and self.tokens.value >= self.max_tokens:
            return "tokens"
        return None


class AgentContext:
    def __init__(self, *, name: str, role: str, index: int, group: str | None, task: str | None,
                 prompt: str | None, params: dict, run_dir: Path, log: EventLog,
                 client: ModelClient, limits: Limits):
        self.name, self.role, self.index, self.group = name, role, index, group
        self.task, self.prompt, self.params = task, prompt, params
        self.run_dir = Path(run_dir)
        self.shared_dir = self.run_dir / "shared"
        self._log, self._client, self._limits = log, client, limits

    # ---- the model
    def ask(self, prompt: str | Messages, *, system: str | None = None, max_tokens: int = 256,
            temperature: float = 0.7) -> str:
        """Ask the model and return its text. Raises ``BudgetExceeded`` when a budget is used up and
        ``ModelError`` if the call fails (retrying or giving up is up to your code).

        The token budget is checked before each call, so calls already running can carry it a
        little past its limit.
        """
        lim = self._limits
        with lim.calls.get_lock():
            used = lim.exhausted()
            if used:
                raise BudgetExceeded(used)
            lim.calls.value += 1
        t_start = time.time()
        completion = self._client.generate(as_messages(prompt, system), max_tokens, temperature)
        t_end = time.time()
        with lim.tokens.get_lock():
            lim.tokens.value += completion.tokens_in + completion.tokens_out
        self._log.emit("llm_call", self.name, t=t_end, t_start=t_start, t_end=t_end,
                       tokens_in=completion.tokens_in, tokens_out=completion.tokens_out)
        return completion.text

    # ---- the log
    def emit(self, type: str, **data: Any) -> dict:
        """Write an event under this agent's name (types: see ``agent_swarm.eventlog``)."""
        return self._log.emit(type, self.name, **data)

    # ---- running and stopping
    def time_left(self) -> float:
        """Seconds until the run's time budget ends (negative once it has)."""
        return self._limits.deadline - time.time()

    def should_stop(self) -> bool:
        """True once anyone asked to stop or any budget is used up. Check this in your loop."""
        return self._limits.stop.is_set() or self._limits.exhausted() is not None

    def request_stop(self) -> None:
        """Ask every agent in the run to stop. Agents finish what they are doing; none is killed at once."""
        self._limits.stop.set()

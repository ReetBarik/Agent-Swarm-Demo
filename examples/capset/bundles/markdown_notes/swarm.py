"""Launch spec for the baseline: agents share only a folder of markdown notes (no messaging).

Version B of the cap-set problem: the deck is cut into 3**k slices, one worker per slice, and a
plain-code orchestrator puts the slices together and checks the whole.
"""

from agent_swarm.swarm import Budget, ModelSpec, Role, Swarm


def make_swarm(n=4, k=2, target=16, seconds=900, max_calls=None, pause=0.0, locked=False, parts=None, hints=True, stop_at_target=True, model="meta-llama/Llama-3.1-8B-Instruct"):
    return Swarm(
        name="markdown_notes",
        model=ModelSpec(name=model, fake="fake.py:reply"),
        roles=[
            Role("worker", "agents.py:worker", count=parts or 3 ** k, prompt="worker.md"),
            Role("orchestrator", "agents.py:orchestrator"),
        ],
        budget=Budget(max_seconds=seconds, max_llm_calls=max_calls),
        task="task.md",
        params={"n": n, "k": k, "target": target, "pause_seconds": pause, "locked": locked, "parts": parts, "hints": hints, "stop_at_target": stop_at_target, "poll_seconds": 1.0},
    )


SWARM = make_swarm()

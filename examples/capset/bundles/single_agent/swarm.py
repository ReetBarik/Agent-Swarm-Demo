"""Control: one agent, whole deck, no communication. Is the target reachable by this model alone?"""

from agent_swarm.swarm import Budget, ModelSpec, Role, Swarm


def make_swarm(n=4, target=16, seconds=240, model="meta-llama/Llama-3.1-8B-Instruct"):
    return Swarm(
        name="single_agent",
        model=ModelSpec(name=model, fake="fake.py:reply"),
        roles=[Role("solver", "agents.py:solver", prompt="solver.md")],
        budget=Budget(max_seconds=seconds),
        task="task.md",
        params={"n": n, "target": target},
    )


SWARM = make_swarm()

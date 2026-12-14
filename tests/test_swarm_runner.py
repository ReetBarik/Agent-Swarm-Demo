"""Checks for the launch bundle, the model client and the runner. No GPU: agents use a stand-in
model function. These tests start real processes.

Run:  python -m pytest tests/test_swarm_runner.py -q
"""

import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from agent_swarm.eventlog import load_run
from agent_swarm.model import ModelError, OpenAICompatClient, as_messages
from agent_swarm.runner import main as runner_main, parse_settings, pick_url, run_bundle
from agent_swarm.swarm import Budget, Bundle, BundleError, ModelSpec, Role, Swarm, bundle_hash, load_bundle, validate

AGENTS = '''
import time

def worker(ctx):
    text = ctx.ask("hello from " + ctx.name)
    (ctx.shared_dir / (ctx.name + ".txt")).write_text(text)
    ctx.emit("note", file=ctx.name + ".txt", bytes=len(text))

def boss(ctx):
    assert ctx.task.startswith("Do the thing"), ctx.task
    assert ctx.prompt == "You are the boss.", ctx.prompt
    assert ctx.params == {"k": 2}, ctx.params
    assert ctx.group == "g1" and ctx.role == "boss" and ctx.index == 0
    ctx.emit("result", ok=True, score=7)

def crasher(ctx):
    raise RuntimeError("boom")

def hang(ctx):
    while True:
        time.sleep(0.1)

def polite(ctx):
    while not ctx.should_stop():
        time.sleep(0.05)

def stopper(ctx):
    time.sleep(0.5)
    ctx.request_stop()

def where(ctx):
    import os
    (ctx.shared_dir / (ctx.name + ".pid")).write_text(str(os.getppid()))   # parent = the runner that started us

def greedy(ctx):
    for _ in range(5):
        ctx.ask("x")
'''

FAKE = '''
def reply(messages, max_tokens, temperature):
    return "re:" + messages[-1]["content"]
'''


def make_bundle(root: Path, roles: str, budget: str = "Budget(max_seconds=30)") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "agents.py").write_text(AGENTS)
    (root / "fake.py").write_text(FAKE)
    (root / "task.md").write_text("Do the thing.\n")
    (root / "boss.md").write_text("You are the boss.")
    (root / "swarm.py").write_text(textwrap.dedent(f'''
        from agent_swarm.swarm import Swarm, Role, Budget, ModelSpec
        SWARM = Swarm(name="test_swarm", model=ModelSpec(name="m", fake="fake.py:reply"),
                      roles=[{roles}], budget={budget}, groups=["g1"], task="task.md", params={{"k": 2}})
    '''))
    return root


def events(run_dir, type_=None):
    ev = load_run(run_dir).events
    return [e for e in ev if type_ is None or e["type"] == type_]


def states(run_dir):
    return {e["agent"]: e["data"] for e in events(run_dir, "agent_state") if e["data"]["state"] != "working"}


# --------------------------------------------------------------------------- the bundle

def good_swarm(**kw):
    base = dict(name="s", model=ModelSpec(name="m"), roles=[Role("w", "agents.py:worker", count=2)], budget=Budget(max_seconds=5))
    base.update(kw)
    return Swarm(**base)


def test_valid_bundle_has_no_problems(tmp_path):
    make_bundle(tmp_path, 'Role("worker", "agents.py:worker", count=2)')
    assert validate(good_swarm(), tmp_path) == []
    bundle = load_bundle(tmp_path)
    assert [name for _, _, name in bundle.agents()] == ["worker-00", "worker-01"]


def test_every_problem_is_reported_at_once(tmp_path):
    make_bundle(tmp_path, 'Role("w", "agents.py:worker")')
    (tmp_path / "broken.py").write_text("def f(:\n")
    swarm = Swarm(
        name="bad name!", model=ModelSpec(name="", fake="fake.py:nope"),
        roles=[
            Role("a", "agents.py:worker", count=0),
            Role("a", "agents.py:missing_function"),
            Role("b c", "nofile.py:f", prompt="nothing.md"),
            Role("d", "../outside.py:f", group="undeclared"),
            Role("e", "broken.py:f"),
            Role("f", "no_colon_here"),
        ],
        budget=Budget(max_seconds=0, max_llm_calls=0, max_tokens=-5),
        groups=["g", "g"], task="gone.md", params={"x": object()},
    )
    text = "\n".join(validate(swarm, tmp_path))
    for expected in ["swarm name", "model: needs", "model.fake", "name used twice", "count must be", "no function named 'missing_function'",
                     "may only contain", "file 'nofile.py' not found", "prompt: file 'nothing.md' not found", "outside the bundle",
                     "group 'undeclared' is not declared", "syntax error", "must look like 'file.py:function'",
                     "max_seconds must be", "max_llm_calls", "max_tokens", "listed twice", "task: file 'gone.md'", "params"]:
        assert expected in text, expected
    with pytest.raises(BundleError) as exc:
        (tmp_path / "swarm.py").write_text(textwrap.dedent('''
            from agent_swarm.swarm import Swarm, Role, Budget, ModelSpec
            SWARM = Swarm(name="x", model=ModelSpec(name="m"), roles=[Role("w", "agents.py:nope", count=0)], budget=Budget(max_seconds=1))
        '''))
        load_bundle(tmp_path)
    assert "no function named 'nope'" in str(exc.value) and "count must be" in str(exc.value)


def test_unusable_manifests(tmp_path):
    with pytest.raises(BundleError, match="no swarm.py"):
        load_bundle(tmp_path)
    (tmp_path / "swarm.py").write_text("x = 1\n")
    with pytest.raises(BundleError, match="must define SWARM"):
        load_bundle(tmp_path)
    (tmp_path / "swarm.py").write_text("raise ValueError('oops')\n")
    with pytest.raises(BundleError, match="ValueError: oops"):
        load_bundle(tmp_path)


def test_bundle_hash_tracks_content(tmp_path):
    make_bundle(tmp_path, 'Role("worker", "agents.py:worker")')
    h1 = bundle_hash(tmp_path)
    assert h1 == bundle_hash(tmp_path)
    (tmp_path / "task.md").write_text("Do the thing differently.\n")
    assert bundle_hash(tmp_path) != h1


# --------------------------------------------------------------------------- the model client

class _Server:
    def __init__(self, reply, status=200):
        outer = self
        self.requests = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body, dict(self.headers)))
                payload = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def test_openai_client_request_and_reply(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")            # a proxy that would break the call if used
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "")                                # this machine may exempt 127.0.0.1; do not
    monkeypatch.setenv("NO_PROXY", "")
    srv = _Server({"choices": [{"message": {"content": "hi there"}}], "usage": {"prompt_tokens": 11, "completion_tokens": 3}})
    try:
        c = OpenAICompatClient(srv.url, "my-model", api_key="k")
        out = c.generate(as_messages("hello", system="be brief"), 50, 0.2)
    finally:
        srv.close()
    assert (out.text, out.tokens_in, out.tokens_out) == ("hi there", 11, 3)
    path, body, headers = srv.requests[0]
    assert path == "/v1/chat/completions"
    assert body == {"model": "my-model", "max_tokens": 50, "temperature": 0.2,
                    "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"}]}
    assert headers["Authorization"] == "Bearer k"


def test_openai_client_estimates_tokens_and_reports_failures():
    srv = _Server({"choices": [{"message": {"content": "x" * 40}}]})
    try:
        out = OpenAICompatClient(srv.url, "m").generate(as_messages("y" * 80), 10, 0.0)
    finally:
        srv.close()
    assert out.tokens_out == 10 and out.tokens_in == 20                 # about 4 characters per token
    bad = _Server({"error": "nope"}, status=500)
    try:
        with pytest.raises(ModelError, match="500"):
            OpenAICompatClient(bad.url, "m").generate(as_messages("a"), 1, 0.0)
    finally:
        bad.close()
    odd = _Server({"unexpected": True})
    try:
        with pytest.raises(ModelError, match="unexpected reply"):
            OpenAICompatClient(odd.url, "m").generate(as_messages("a"), 1, 0.0)
    finally:
        odd.close()
    with pytest.raises(ModelError, match="could not get a reply"):
        OpenAICompatClient("http://127.0.0.1:9/v1", "m", timeout=2).generate(as_messages("a"), 1, 0.0)


def test_as_messages():
    assert as_messages("hi") == [{"role": "user", "content": "hi"}]
    given = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert as_messages(given, "sys")[0] == {"role": "system", "content": "sys"} and len(as_messages(given, "sys")) == 3
    assert as_messages(given) == given


# --------------------------------------------------------------------------- running

def test_a_normal_run(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("worker", "agents.py:worker", count=3), Role("boss", "agents.py:boss", group="g1", prompt="boss.md")')
    s = run_bundle(b, tmp_path / "run", use_fake=True, extra_meta={"seed": 5})
    assert (s.reason, s.n_agents, s.n_failed, s.llm_calls) == ("finished", 4, 0, 3)
    run = load_run(tmp_path / "run")
    assert run.meta["arm"] == "test_swarm" and run.meta["n_agents"] == 4 and run.meta["seed"] == 5
    assert run.meta["bundle_sha256"] == bundle_hash(b) and run.meta["roles"] == {"worker": 3, "boss": 1}
    assert run.meta["params"] == {"k": 2} and run.meta["fake_model"] is True
    assert {a: st["state"] for a, st in states(tmp_path / "run").items()} == {f"worker-0{i}": "done" for i in range(3)} | {"boss-00": "done"}
    for i in range(3):                                                     # each worker got the stand-in model's reply
        assert (tmp_path / "run/shared" / f"worker-0{i}.txt").read_text() == f"re:hello from worker-0{i}"
    calls = events(tmp_path / "run", "llm_call")
    assert len(calls) == 3 and all(e["data"]["tokens_in"] > 0 and e["data"]["t_end"] >= e["data"]["t_start"] for e in calls)
    assert [e["data"]["score"] for e in events(tmp_path / "run", "result")] == [7]
    ends = events(tmp_path / "run", "run_end")
    assert len(ends) == 1 and ends[0]["data"]["reason"] == "finished" and events(tmp_path / "run")[0]["type"] == "run_start"


def test_run_refuses_a_folder_that_holds_a_run_and_a_missing_model(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("worker", "agents.py:worker")')
    run_bundle(b, tmp_path / "run", use_fake=True)
    with pytest.raises(BundleError, match="already holds a run"):
        run_bundle(b, tmp_path / "run", use_fake=True)
    with pytest.raises(BundleError, match="no model server address"):
        run_bundle(b, tmp_path / "run2")
    assert not (tmp_path / "run2").exists()                                # nothing was started or written


def test_call_budget_is_shared_by_all_agents(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("g", "agents.py:greedy", count=3)', "Budget(max_seconds=30, max_llm_calls=4)")
    s = run_bundle(b, tmp_path / "run", use_fake=True)
    assert s.llm_calls == 4 and len(events(tmp_path / "run", "llm_call")) == 4
    assert {st["state"] for st in states(tmp_path / "run").values()} == {"out_of_budget"}
    assert s.reason == "finished" and s.n_failed == 0                      # running out of budget is not an error


def test_token_budget_stops_further_calls(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("g", "agents.py:greedy")', "Budget(max_seconds=30, max_tokens=5)")
    s = run_bundle(b, tmp_path / "run", use_fake=True)
    # the budget is checked before each call: calls go on while the total is under 5 (2 tokens per call here),
    # so three calls run (0, 2, 4 used before each), then the fourth is refused. This overshoot is documented.
    assert (s.llm_calls, s.tokens) == (3, 6)
    assert states(tmp_path / "run")["g-00"] == {"state": "out_of_budget", "budget": "tokens"}


def test_one_agent_crashing_does_not_stop_the_others(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("bad", "agents.py:crasher"), Role("worker", "agents.py:worker", count=2)')
    s = run_bundle(b, tmp_path / "run", use_fake=True)
    assert (s.reason, s.n_failed, s.llm_calls) == ("agent_error", 1, 2)
    st = states(tmp_path / "run")
    assert st["bad-00"]["state"] == "failed" and "RuntimeError: boom" in st["bad-00"]["error"] and "Traceback" in st["bad-00"]["traceback"]
    assert st["worker-00"]["state"] == st["worker-01"]["state"] == "done"
    assert events(tmp_path / "run", "run_end")[0]["data"]["failed"] == ["bad-00"]


def test_stop_request_ends_the_run_and_polite_agents_leave_cleanly(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("p", "agents.py:polite", count=2), Role("s", "agents.py:stopper")', "Budget(max_seconds=60)")
    t0 = time.time()
    s = run_bundle(b, tmp_path / "run", use_fake=True)
    assert s.reason == "stopped" and time.time() - t0 < 30
    assert {st["state"] for st in states(tmp_path / "run").values()} == {"done"}


def test_time_budget_terminates_agents_that_ignore_it(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("h", "agents.py:hang"), Role("p", "agents.py:polite")', "Budget(max_seconds=2)")
    t0 = time.time()
    s = run_bundle(b, tmp_path / "run", use_fake=True, grace=1.0)
    assert s.reason == "time_budget" and time.time() - t0 < 25
    st = states(tmp_path / "run")
    assert st["h-00"]["state"] == "terminated" and st["p-00"]["state"] == "done"
    assert s.n_failed == 0                                                 # terminated by the runner is not a failure


def test_command_line_check_and_run(tmp_path, capsys):
    b = make_bundle(tmp_path / "b", 'Role("worker", "agents.py:worker", count=2)')
    assert runner_main([str(b), "--check"]) == 0 and "bundle ok" in capsys.readouterr().out
    assert runner_main([str(b), str(tmp_path / "run"), "--fake"]) == 0 and "run ended: finished" in capsys.readouterr().out
    assert runner_main([str(tmp_path / "nope"), "--check"]) == 2 and "no swarm.py" in capsys.readouterr().err


def test_agents_are_spread_over_several_model_servers():
    urls = "http://a:8000/v1, http://b:8001/v1,http://c:8002/v1"
    assert [pick_url(urls, i) for i in range(7)] == ["http://a:8000/v1", "http://b:8001/v1", "http://c:8002/v1"] * 2 + ["http://a:8000/v1"]
    assert pick_url("http://only:1/v1", 5) == "http://only:1/v1"


# --------------------------------------------------------------------------- settings from the command line

def make_parameterized_bundle(root: Path) -> Path:
    make_bundle(root, 'Role("worker", "agents.py:worker", count=2)')
    with open(root / "swarm.py", "a") as fh:
        fh.write(textwrap.dedent('''
            def make_swarm(workers=2, k=2):
                return Swarm(name="test_swarm", model=ModelSpec(name="m", fake="fake.py:reply"),
                             roles=[Role("worker", "agents.py:worker", count=workers)],
                             budget=Budget(max_seconds=30), task="task.md", params={"k": k})
        '''))
    return root


def test_settings_are_parsed_as_json_else_text():
    assert parse_settings(["k=3", "x=0.5", "ok=true", "name=abc", "s=\"7\""]) == {"k": 3, "x": 0.5, "ok": True, "name": "abc", "s": "7"}
    for bad in ["k", "=3", "a b=1"]:
        with pytest.raises(BundleError, match="KEY=VALUE"):
            parse_settings([bad])


def test_settings_build_the_swarm_without_copying_the_bundle(tmp_path):
    b = make_parameterized_bundle(tmp_path / "b")
    assert len(load_bundle(b).agents()) == 2                               # no settings: SWARM as written
    assert len(load_bundle(b, {"workers": 5}).agents()) == 5
    assert load_bundle(b, {"k": 9}).swarm.params == {"k": 9}


def test_settings_that_cannot_be_used_are_reported(tmp_path):
    b = make_parameterized_bundle(tmp_path / "b")
    with pytest.raises(BundleError, match="does not accept.*workers.*bogus|does not accept.*bogus"):
        load_bundle(b, {"bogus": 1})
    plain = make_bundle(tmp_path / "plain", 'Role("worker", "agents.py:worker")')
    with pytest.raises(BundleError, match="no make_swarm"):
        load_bundle(plain, {"k": 1})


def test_a_run_with_settings_records_them_and_every_agent_uses_them(tmp_path):
    b = make_parameterized_bundle(tmp_path / "b")
    assert runner_main([str(b), str(tmp_path / "run"), "--fake", "--set", "workers=4", "--set", "k=2", "--arm", "four"]) == 0
    run = load_run(tmp_path / "run")
    assert run.meta["arm"] == "four" and run.meta["n_agents"] == 4 and run.meta["settings"] == {"workers": 4, "k": 2}
    assert sorted(states(tmp_path / "run")) == [f"worker-0{i}" for i in range(4)]
    assert all(st["state"] == "done" for st in states(tmp_path / "run").values())
    assert runner_main([str(b), str(tmp_path / "run2"), "--fake", "--set", "bogus=1"]) == 2   # a bad setting stops before any process starts
    assert not (tmp_path / "run2").exists()


# --------------------------------------------------------------------------- several nodes (two runners on one machine)

def start_node(bundle, run_dir, rank, count, *extra):
    cmd = [sys.executable, "-m", "agent_swarm.runner", str(bundle), str(run_dir), "--fake",
           "--node-rank", str(rank), "--node-count", str(count), *extra]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def finish(*procs, timeout=90):
    return [p.communicate(timeout=timeout)[0] for p in procs]


def test_agents_are_dealt_to_nodes_round_robin_and_one_run_is_logged(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("w", "agents.py:where", count=5)')
    run = tmp_path / "run"
    nodes = [start_node(b, run, r, 2) for r in (1, 0)]                     # the follower may start first
    finish(*nodes)
    assert [n.returncode for n in nodes] == [0, 0]
    pid = {i: int((run / "shared" / f"w-0{i}.pid").read_text()) for i in range(5)}
    assert pid[0] == pid[2] == pid[4] != pid[1] and pid[1] == pid[3]       # agent n runs on node n % 2
    assert {st["state"] for st in states(run).values()} == {"done"} and len(states(run)) == 5
    meta = load_run(run).meta
    assert meta["n_agents"] == 5 and meta["node_count"] == 2
    assert len(events(run, "run_start")) == 1 and len(events(run, "run_end")) == 1
    end = events(run, "run_end")[0]["data"]
    assert end["reason"] == "finished" and end["nodes"] == 2 and end["missing_nodes"] == [] and end["n_failed"] == 0


def test_node_counts_are_summed_and_a_failure_on_any_node_is_reported(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("worker", "agents.py:worker", count=3), Role("bad", "agents.py:crasher")')
    run = tmp_path / "run"                                                 # worker-00, 02 and bad-00 are on node 0 / 1 as n % 2
    finish(*[start_node(b, run, r, 2) for r in (0, 1)])
    end = events(run, "run_end")[0]["data"]
    assert end["reason"] == "agent_error" and end["failed"] == ["bad-00"] and end["llm_calls"] == 3


def test_a_stop_request_on_one_node_stops_the_other(tmp_path):
    # polite-00, 01, 02 are agents 0-2; the stopper is agent 3 and runs on node 1; polite-00 and -02 are on node 0
    b = make_bundle(tmp_path / "b", 'Role("p", "agents.py:polite", count=3), Role("s", "agents.py:stopper")', "Budget(max_seconds=120)")
    run = tmp_path / "run"
    t0 = time.time()
    finish(*[start_node(b, run, r, 2) for r in (0, 1)])
    assert time.time() - t0 < 60
    assert events(run, "run_end")[0]["data"]["reason"] == "stopped"
    assert {st["state"] for st in states(run).values()} == {"done"}


def test_a_node_that_never_hears_from_rank_zero_gives_up(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("w", "agents.py:worker")')
    with pytest.raises(BundleError, match="never wrote"):
        run_bundle(b, tmp_path / "run", use_fake=True, node_rank=1, node_count=2, node_wait=0.5)
    with pytest.raises(BundleError, match="node rank"):
        run_bundle(b, tmp_path / "run", use_fake=True, node_rank=2, node_count=2)


def test_a_node_that_does_not_report_is_listed_as_missing(tmp_path):
    b = make_bundle(tmp_path / "b", 'Role("w", "agents.py:worker", count=2)')
    s = run_bundle(b, tmp_path / "run", use_fake=True, node_rank=0, node_count=2, grace=0.5, node_wait=0.5)   # rank 1 never starts
    end = events(tmp_path / "run", "run_end")[0]["data"]
    assert end["missing_nodes"] == [1] and s.reason == "agent_error"

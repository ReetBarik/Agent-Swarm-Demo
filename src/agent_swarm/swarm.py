"""The launch bundle: what a scientist hands the infrastructure.

A bundle is a folder::

    my_swarm/
      swarm.py        defines SWARM = Swarm(...): who exists, how many, limits, which files to run
      agents.py       the scientist's code: one function per role, ``def worker(ctx): ...``
      task.md         the task text every agent can read as ``ctx.task``
      worker.md       optional role prompts, read as ``ctx.prompt``
      ...             anything else the agents need (their problem checker, tools, data)

A bundle may also define ``make_swarm(**settings)``: the same ``Swarm``, built from the scientist's
own knobs, so one bundle serves many runs (``--set key=value`` on the command line).

``swarm.py`` holds only what the infrastructure must know to start and limit the run. Everything
about what agents do is in the scientist's own files. ``validate`` checks the whole bundle
before any compute is spent and reports every problem at once.

Entry points are written ``"file.py:function"``, relative to the bundle folder.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class BundleError(Exception):
    """The bundle cannot be used. The message lists every problem found."""


@dataclass
class Budget:
    """Limits for the whole run, shared by all agents."""

    max_seconds: float
    max_llm_calls: int | None = None
    max_tokens: int | None = None          # input plus output tokens, summed over all agents


@dataclass
class ModelSpec:
    """The model agents talk to.

    ``name`` is the model id sent to the server. ``base_url`` is the server address (it can also
    be given when launching, which is how a run learns the address of a server started for it).
    ``fake`` is an optional entry point of a stand-in function ``f(messages, max_tokens,
    temperature) -> str``, used for a dry run with no GPU.
    """

    name: str
    base_url: str | None = None
    fake: str | None = None


@dataclass
class Role:
    name: str
    entry: str                              # "file.py:function"; the function takes one argument, the context
    count: int = 1
    group: str | None = None
    prompt: str | None = None               # text file read as ctx.prompt


@dataclass
class Swarm:
    name: str
    model: ModelSpec
    roles: list[Role]
    budget: Budget
    groups: list[str] = field(default_factory=list)
    task: str | None = None                 # text file read as ctx.task by every agent
    params: dict[str, Any] = field(default_factory=dict)   # the scientist's own settings, read as ctx.params


@dataclass
class Bundle:
    dir: Path
    swarm: Swarm

    def agents(self) -> list[tuple[Role, int, str]]:
        """Every agent to start as ``(role, index within role, name)``; names look like ``worker-03``."""
        return [(r, i, f"{r.name}-{i:02d}") for r in self.swarm.roles for i in range(r.count)]


def split_entry(entry: str) -> tuple[str, str]:
    file, sep, func = entry.partition(":")
    if not sep or not file or not func:
        raise ValueError(f"entry {entry!r} must look like 'file.py:function'")
    return file, func


def _inside(root: Path, rel: str) -> Path | None:
    path = (root / rel).resolve()
    return path if path == root or root in path.parents else None


def _check_entry(root: Path, entry: str, what: str, errors: list[str]) -> None:
    try:
        file, func = split_entry(entry)
    except ValueError as exc:
        errors.append(f"{what}: {exc}")
        return
    path = _inside(root, file)
    if path is None:
        errors.append(f"{what}: {file!r} is outside the bundle folder")
    elif not path.is_file():
        errors.append(f"{what}: file {file!r} not found in the bundle")
    else:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=file)
        except SyntaxError as exc:
            errors.append(f"{what}: {file} has a syntax error on line {exc.lineno}: {exc.msg}")
            return
        defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if func not in defined:
            errors.append(f"{what}: {file} has no function named {func!r} (found: {sorted(defined) or 'none'})")


def _check_file(root: Path, rel: str, what: str, errors: list[str]) -> None:
    path = _inside(root, rel)
    if path is None:
        errors.append(f"{what}: {rel!r} is outside the bundle folder")
    elif not path.is_file():
        errors.append(f"{what}: file {rel!r} not found in the bundle")


def validate(swarm: Swarm, root: Path) -> list[str]:
    """Every problem with the bundle, as readable sentences. Empty list means it is usable."""
    root = Path(root).resolve()
    errors: list[str] = []
    if not isinstance(swarm.name, str) or not _NAME_RE.match(swarm.name):
        errors.append(f"swarm name {swarm.name!r} may only contain letters, digits, _ . -")
    if not isinstance(swarm.model, ModelSpec):
        errors.append("model: needs a ModelSpec with a name")
    else:
        if not swarm.model.name:
            errors.append("model: needs a ModelSpec with a name")
        if swarm.model.fake:
            _check_entry(root, swarm.model.fake, "model.fake", errors)
    if not swarm.roles:
        errors.append("roles: at least one role is needed")
    seen: set[str] = set()
    for r in swarm.roles:
        where = f"role {r.name!r}"
        if not isinstance(r.name, str) or not _NAME_RE.match(r.name):
            errors.append(f"{where}: name may only contain letters, digits, _ . -")
        if r.name in seen:
            errors.append(f"{where}: name used twice")
        seen.add(r.name)
        if not isinstance(r.count, int) or isinstance(r.count, bool) or r.count < 1:
            errors.append(f"{where}: count must be a whole number of at least 1, got {r.count!r}")
        _check_entry(root, r.entry, f"{where} entry", errors)
        if r.prompt is not None:
            _check_file(root, r.prompt, f"{where} prompt", errors)
        if r.group is not None and r.group not in swarm.groups:
            errors.append(f"{where}: group {r.group!r} is not declared in groups={swarm.groups}")
    if len(set(swarm.groups)) != len(swarm.groups):
        errors.append("groups: a group name is listed twice")
    b = swarm.budget
    if not isinstance(b, Budget):
        errors.append("budget: needs a Budget(max_seconds=...)")
    else:
        if not (isinstance(b.max_seconds, (int, float)) and not isinstance(b.max_seconds, bool) and b.max_seconds > 0):
            errors.append("budget: max_seconds must be a number above 0")
        for field_name in ("max_llm_calls", "max_tokens"):
            v = getattr(b, field_name)
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
                errors.append(f"budget: {field_name} must be a whole number of at least 1 (or left out), got {v!r}")
    if swarm.task is not None:
        _check_file(root, swarm.task, "task", errors)
    try:
        json.dumps(swarm.params)
    except (TypeError, ValueError) as exc:
        errors.append(f"params: must be plain JSON values (numbers, text, lists, dicts): {exc}")
    return errors


def load_bundle(path: str | Path, settings: dict[str, Any] | None = None) -> Bundle:
    """Read ``swarm.py`` from the folder and check the whole bundle. Raises ``BundleError``.

    ``settings`` (from the command line, ``--set key=value``) are given to the bundle's own
    ``make_swarm(**settings)``; the framework does not know what they mean. Without settings the
    bundle's ``SWARM`` is used as written.
    """
    root = Path(path).resolve()
    manifest = root / "swarm.py"
    if not manifest.is_file():
        raise BundleError(f"{root} has no swarm.py")
    spec = importlib.util.spec_from_file_location("_swarm_manifest", manifest)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:                      # the scientist's own file failed: say where
        raise BundleError(f"swarm.py could not be read: {type(exc).__name__}: {exc}") from exc
    if settings:
        factory = getattr(module, "make_swarm", None)
        if not callable(factory):
            raise BundleError("settings were given, but swarm.py defines no make_swarm(**settings)")
        try:
            swarm = factory(**settings)
        except TypeError as exc:                  # most likely a setting name the factory does not take
            raise BundleError(f"make_swarm does not accept these settings {sorted(settings)}: {exc}; "
                              f"it takes: {inspect.signature(factory)}") from exc
        except Exception as exc:
            raise BundleError(f"make_swarm failed: {type(exc).__name__}: {exc}") from exc
    else:
        swarm = getattr(module, "SWARM", None)
    if not isinstance(swarm, Swarm):
        raise BundleError("swarm.py must define SWARM = Swarm(...)" + (" and make_swarm must return a Swarm" if settings else ""))
    errors = validate(swarm, root)
    if errors:
        raise BundleError("the bundle has problems:\n  - " + "\n  - ".join(errors))
    return Bundle(dir=root, swarm=swarm)


def bundle_hash(root: Path) -> str:
    """A fingerprint of the bundle's files, recorded with each run so it can be reproduced."""
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            h.update(str(p.relative_to(root)).encode())
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()

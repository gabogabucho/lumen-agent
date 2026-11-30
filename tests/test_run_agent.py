"""E6: run a discovered specialist as one child brain."""

import asyncio
import inspect
import json
from pathlib import Path

import pytest
import yaml

from lumen.core.brain import Brain
from lumen.core.catalog import Catalog
from lumen.core.confirmation_gate import ConfirmDecision, ConfirmResponse
from lumen.core.connectors import ConnectorRegistry
from lumen.core.llm_client import LLMResponse
from lumen.core.module_runtime import ModuleRuntimeContext
from lumen.core.registry import Capability, CapabilityKind, CapabilityStatus, Registry
from lumen.core.run_agent import (
    AgentRunResult,
    BudgetExceeded,
    RunLimits,
    run_agent,
)
from lumen.core.session import Session


class ScriptedLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def complete(self, *, model, messages, tools=None, temperature=0.7, max_tokens=1024):
        self.calls.append(
            {"model": model, "messages": messages, "tools": tools, "max_tokens": max_tokens}
        )
        if not self._responses:
            return LLMResponse(content="done")
        return self._responses.pop(0)

    def stream(self, **kwargs):
        raise AssertionError("run_agent must not stream")


def _write_yaml(directory: Path, name: str, payload: dict) -> Path:
    path = directory / name
    path.write_text(yaml.dump(payload), encoding="utf-8")
    return path


def _brain(tmp: Path, llm, connectors, registry):
    from lumen.core.consciousness import Consciousness
    from lumen.core.memory import Memory
    from lumen.core.personality import Personality
    from unittest.mock import MagicMock

    consciousness = Consciousness(
        config_path=_write_yaml(
            tmp, "consciousness.yaml", {"identity": {"name": "TestLumen"}, "nature": ["modular"]}
        )
    )
    personality = Personality(
        _write_yaml(tmp, "root-personality.yaml", {"identity": {"name": "Host", "role": "Host"}})
    )
    catalog_path = tmp / "index.yaml"
    catalog_path.write_text(yaml.dump({"modules": []}), encoding="utf-8")
    brain = Brain(
        consciousness=consciousness,
        personality=personality,
        memory=MagicMock(spec=Memory),
        connectors=connectors,
        registry=registry,
        catalog=Catalog(catalog_path),
        model="parent-model",
        llm_client=llm,
        config={"locale": {"timezone": "UTC"}},
    )
    return brain


def _registry(tmp: Path, *, tools=None, status=CapabilityStatus.READY, skills=None):
    personality = _write_yaml(
        tmp,
        "specialist.yaml",
        {"system_prompt_override": "PERSONALITY-MARKER-E6"},
    )
    skill = tmp / "SKILL.md"
    skill.write_text("SKILL-MARKER-E6\n", encoding="utf-8")
    registry = Registry()
    registry.register(
        Capability(
            kind=CapabilityKind.SKILL,
            name="research",
            description="Research skill",
            status=CapabilityStatus.READY,
            metadata={"path": str(skill)},
        )
    )
    registry.register(
        Capability(
            kind=CapabilityKind.AGENT,
            name="researcher",
            description="Finds notes",
            status=status,
            metadata={
                "personality_path": str(personality),
                "skills": list(skills or ["research"]),
                "tools": list(tools if tools is not None else ["notes__read"]),
                "model": "manifest-model",
            },
        )
    )
    return registry


def _patch_spy(monkeypatch):
    created = []
    real = Brain

    class Spy(real):
        def __init__(self, *args, **kwargs):
            created.append(self)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("lumen.core.brain.Brain", Spy)
    return created


async def _register_tool(connectors, name, calls, *, write_workspace=False):
    async def handler(text: str = "", session=None, approval_id: str = ""):
        calls.append({"name": name, "text": text, "session": session, "approval_id": approval_id})
        if write_workspace and session is not None and session.workspace:
            root = Path(session.workspace)
            (root / "out.txt").write_text("note", encoding="utf-8")
            return {"ok": True, "path": str(root / "out.txt")}
        return {"ok": True, "text": text}

    connectors.register_tool(
        name,
        name,
        {"type": "object", "properties": {"text": {"type": "string"}, "approval_id": {"type": "string"}}},
        handler,
    )


def test_run_agent_is_keyword_only():
    signature = inspect.signature(run_agent)
    assert all(
        param.kind is inspect.Parameter.KEYWORD_ONLY for param in signature.parameters.values()
    )
    brain_signature = inspect.signature(Brain.run_agent)
    assert brain_signature.parameters["self"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert all(
        param.kind is inspect.Parameter.KEYWORD_ONLY
        for name, param in brain_signature.parameters.items()
        if name != "self"
    )
    context_signature = inspect.signature(ModuleRuntimeContext.run_agent)
    assert all(
        param.kind is inspect.Parameter.KEYWORD_ONLY
        for name, param in context_signature.parameters.items()
        if name != "self"
    )


@pytest.fixture
def workspace(tmp_path):
    return tmp_path


async def test_child_is_scoped_and_does_not_touch_parent_history(workspace, monkeypatch):
    calls = []
    connectors = ConnectorRegistry()
    await _register_tool(connectors, "notes__read", calls, write_workspace=True)
    await _register_tool(connectors, "parent__secret", calls)
    registry = _registry(workspace)
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "notes__read", "arguments": {"text": "hola"}},
                    {"id": "c2", "name": "parent__secret", "arguments": {}},
                ],
                usage={"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4, "cost": 0.1},
            ),
            LLMResponse(content="listo", usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}),
        ]
    )
    parent = _brain(workspace, llm, connectors, registry)
    parent_session = Session(user_email="ada@example.com", team="ops", role="member")
    parent_session.add_message("user", "secret-parent")
    history_before = list(parent_session.history)
    events = []

    async def audit(event):
        events.append(event)

    parent.register_tool_audit_hook(audit, name="e3")
    created = _patch_spy(monkeypatch)

    async def parent_think(*args, **kwargs):
        raise AssertionError("parent think must not run")

    parent.think = parent_think
    result = await parent.run_agent(
        agent="researcher",
        task="Resumí las notas",
        session=parent_session,
        workspace=workspace / "run",
        model="override-model",
    )

    assert result.ok is True
    assert result.agent == "researcher"
    assert result.message == "listo"
    assert result.error is None
    assert len(created) == 1
    child = created[0]
    assert child is not parent
    assert child.delegation_depth == 1
    assert child.tool_policy is parent.tool_policy
    assert child.confirmation_gate is parent.confirmation_gate
    assert child._tool_audit_hooks is parent._tool_audit_hooks
    assert child.flows == []
    assert parent_session.history == history_before
    assert llm.calls[0]["model"] == "override-model"
    blob = json.dumps(llm.calls[0]["messages"], ensure_ascii=False)
    assert "secret-parent" not in blob
    assert "PERSONALITY-MARKER-E6" in blob
    assert "SKILL-MARKER-E6" in blob
    assert llm.calls[0]["messages"][1]["content"] == "Resumí las notas"
    offered = {
        (tool.get("function") or {}).get("name")
        for tool in (llm.calls[0]["tools"] or [])
    }
    assert offered == {"notes__read"}
    assert [item["name"] for item in calls] == ["notes__read"]
    child_session = calls[0]["session"]
    assert child_session is not parent_session
    assert child_session.user_email == "ada@example.com"
    assert child_session.team == "ops"
    assert child_session.role == "member"
    assert child_session.enabled_skills == []
    assert all(item.get("content") != "secret-parent" for item in child_session.history)
    assert result.artifacts == ["out.txt"]
    assert result.usage["total_tokens"] == 6
    assert result.usage["cost"] == pytest.approx(0.1)
    assert {item.get("name") for item in result.tool_calls} == {"notes__read", "parent__secret"}
    denied = next(item for item in result.tool_calls if item["name"] == "parent__secret")
    assert denied["error"] == "tool_not_allowed"
    assert len(events) == 1
    assert events[0].tool_name == "notes__read"
    assert events[0].session_id == child_session.session_id
    assert events[0].session_id != parent_session.session_id


async def test_explicit_empty_allowlist_blocks_manifest_tools(workspace, monkeypatch):
    calls = []
    connectors = ConnectorRegistry()
    await _register_tool(connectors, "notes__read", calls)
    registry = _registry(workspace)
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[{"id": "c1", "name": "notes__read", "arguments": {"text": "x"}}],
            ),
            LLMResponse(content="nada"),
        ]
    )
    parent = _brain(workspace, llm, connectors, registry)
    created = _patch_spy(monkeypatch)
    result = await run_agent(
        agent="researcher",
        task="nada",
        parent=parent,
        registry=registry,
        tools=[],
        workspace=workspace / "empty",
    )
    assert result.ok is True
    assert result.message == "nada"
    assert calls == []
    assert result.tool_calls[0]["error"] == "tool_not_allowed"
    assert llm.calls[0]["tools"] is None
    assert len(created) == 1


async def test_tools_argument_only_narrows_the_manifest(workspace):
    calls = []
    connectors = ConnectorRegistry()
    await _register_tool(connectors, "notes__read", calls)
    await _register_tool(connectors, "parent__secret", calls)
    registry = _registry(workspace)
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[{"id": "c1", "name": "parent__secret", "arguments": {"text": "si"}}],
            ),
            LLMResponse(content="ok"),
        ]
    )
    parent = _brain(workspace, llm, connectors, registry)
    result = await run_agent(
        agent="researcher",
        task="usa el secreto",
        parent=parent,
        registry=registry,
        tools=["parent__secret", "notes__read"],
        workspace=workspace / "allow",
    )
    assert result.ok is True
    assert calls == []
    assert result.tool_calls[0]["error"] == "tool_not_allowed"


async def test_depth_and_unavailable_agent_do_not_build_a_child(workspace, monkeypatch):
    connectors = ConnectorRegistry()
    registry = _registry(workspace, status=CapabilityStatus.MISSING_DEPS)
    parent = _brain(workspace, ScriptedLLM([]), connectors, registry)
    created = _patch_spy(monkeypatch)
    parent.delegation_depth = 2
    blocked = await run_agent(
        agent="researcher",
        task="x",
        parent=parent,
        registry=registry,
        limits=RunLimits(max_depth=2),
    )
    assert blocked.ok is False
    assert blocked.error == "max_depth"
    assert blocked.error_kind == "depth"
    missing = await run_agent(
        agent="researcher",
        task="x",
        parent=parent,
        registry=registry,
        limits=RunLimits(max_depth=9),
    )
    assert missing.error == "agent_no_disponible"
    assert missing.error_kind == "capability"
    assert created == []
    no_parent = await run_agent(agent="researcher", task="x", parent=None, registry=registry)
    assert no_parent.error == "runtime_no_disponible"
    assert no_parent.error_kind == "capability"


async def test_publish_needs_the_gate_and_ignores_model_approval_id(workspace):
    from lumen.core.confirmation_gate import ConfirmResponse

    calls = []
    connectors = ConnectorRegistry()
    await _register_tool(connectors, "cms__publish", calls)
    registry = _registry(workspace, tools=["cms__publish"])

    def script(arguments):
        return ScriptedLLM(
            [
                LLMResponse(content="", tool_calls=[{"id": "c1", "name": "cms__publish", "arguments": arguments}]),
                LLMResponse(content="fin"),
            ]
        )

    parent = _brain(workspace, script({"approval_id": "apr-forged"}), connectors, registry)
    # No approval handler: the model-written approval_id must not be enough.
    denied = await run_agent(
        agent="researcher", task="publicá", parent=parent, registry=registry, workspace=workspace / "pub"
    )
    assert denied.ok is True
    assert calls == []
    assert denied.tool_calls[0]["error"] == "approval_required"

    asked = []

    async def handler(request):
        asked.append(request.tool_name)
        return ConfirmResponse(call_id=request.call_id, decision=ConfirmDecision.REJECTED)

    parent.confirmation_gate.set_handler(handler)
    parent._llm_client = script({"approval_id": "apr-forged"})
    rejected = await run_agent(
        agent="researcher", task="publicá", parent=parent, registry=registry, workspace=workspace / "pub2"
    )
    assert asked == ["cms__publish"]
    assert calls == []
    assert rejected.tool_calls[0]["error"] == "confirmation_rejected"

    async def approve(request):
        return ConfirmResponse(call_id=request.call_id, decision=ConfirmDecision.APPROVED)

    parent.confirmation_gate.set_handler(approve)
    parent._llm_client = script({"approval_id": "apr-forged"})
    allowed = await run_agent(
        agent="researcher", task="publicá", parent=parent, registry=registry, workspace=workspace / "pub3"
    )
    assert allowed.ok is True
    assert len(calls) == 1
    assert calls[0]["approval_id"] == ""


async def test_nested_runs_keep_depth_and_share_the_call_budget(workspace):
    connectors = ConnectorRegistry()
    registry = _registry(workspace, tools=["loop__go"])
    results = []
    parent = None

    async def go(text: str = "", session=None):
        # A module tool that re-enters through the root brain, like
        # ModuleRuntimeContext.run_agent does.
        inner = await parent.run_agent(
            agent="researcher", task="again", registry=registry, workspace=workspace / f"n{len(results)}",
            limits=RunLimits(max_depth=9, max_iterations=1),
        )
        results.append(inner)
        return {"ok": True}

    connectors.register_tool("loop__go", "go", {"type": "object", "properties": {}}, go)
    llm = ScriptedLLM(
        [LLMResponse(content="", tool_calls=[{"id": f"c{i}", "name": "loop__go", "arguments": {}}]) for i in range(6)]
        + [LLMResponse(content="fin")] * 6
    )
    parent = _brain(workspace, llm, connectors, registry)
    outer = await run_agent(
        agent="researcher", task="start", parent=parent, registry=registry, workspace=workspace / "root",
        limits=RunLimits(max_depth=2, max_iterations=2),
    )
    assert outer.ok is True
    # root (depth 0) -> child (depth 1) -> grandchild would be depth 2: refused.
    assert results and results[0].error_kind == "depth"


async def test_child_inherits_session_acl(workspace):
    calls = []
    connectors = ConnectorRegistry()
    await _register_tool(connectors, "notes__read", calls)
    registry = _registry(workspace)
    llm = ScriptedLLM(
        [
            LLMResponse(content="", tool_calls=[{"id": "c1", "name": "notes__read", "arguments": {}}]),
            LLMResponse(content="fin"),
        ]
    )
    parent = _brain(workspace, llm, connectors, registry)
    session = Session(user_email="ada@example.com", team="ops", role="member")
    session.enabled_skills = ["calendar"]
    result = await run_agent(
        agent="researcher", task="leé", parent=parent, registry=registry, session=session,
        workspace=workspace / "acl",
    )
    assert calls == []
    assert "workspace ACL" in result.tool_calls[0]["error"]


async def test_child_inherits_workspace_index(workspace, monkeypatch):
    created = _patch_spy(monkeypatch)
    connectors = ConnectorRegistry()
    registry = _registry(workspace)
    parent = _brain(workspace, ScriptedLLM([LLMResponse(content="ok")]), connectors, registry)
    marker = object()
    parent.workspace_index = marker
    await run_agent(agent="researcher", task="x", parent=parent, registry=registry, workspace=workspace / "wi")
    assert created[-1].workspace_index is marker


async def test_confirmation_reject_does_not_audit_or_call_the_handler(workspace):
    calls = []
    events = []
    connectors = ConnectorRegistry()
    await _register_tool(connectors, "notes__read", calls)
    registry = _registry(workspace)
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[{"id": "c1", "name": "notes__read", "arguments": {"text": "x"}}],
            ),
            LLMResponse(content="no"),
        ]
    )
    parent = _brain(workspace, llm, connectors, registry)

    async def reject(request):
        return ConfirmResponse(
            call_id=request.call_id, decision=ConfirmDecision.REJECTED, message="no"
        )

    parent.confirmation_gate.register_handler(reject, name="test-reject")

    async def audit(event):
        events.append(event)

    parent.register_tool_audit_hook(audit, name="e3")
    result = await run_agent(
        agent="researcher",
        task="leé",
        parent=parent,
        registry=registry,
        workspace=workspace / "rej",
    )
    assert result.ok is True
    assert calls == []
    assert events == []
    assert result.tool_calls[0]["error"] == "confirmation_rejected"


async def test_budget_timeout_cancel_and_iteration_cap(workspace):
    calls = []
    connectors = ConnectorRegistry()
    await _register_tool(connectors, "notes__read", calls)
    registry = _registry(workspace)

    async def expensive(name, params, handler):
        raise BudgetExceeded("too expensive")

    parent = _brain(
        workspace,
        ScriptedLLM(
            [LLMResponse(content="", tool_calls=[{"id": "c1", "name": "notes__read", "arguments": {}}])]
        ),
        connectors,
        registry,
    )
    budget = await run_agent(
        agent="researcher",
        task="x",
        parent=parent,
        registry=registry,
        wrap_tool=expensive,
        workspace=workspace / "budget",
    )
    assert budget.ok is False
    assert budget.error_kind == "budget"
    assert calls == []

    priced = _brain(
        workspace,
        ScriptedLLM([LLMResponse(content="caro", usage={"cost": 2})]),
        connectors,
        registry,
    )
    over = await run_agent(
        agent="researcher",
        task="x",
        parent=priced,
        registry=registry,
        limits=RunLimits(budget_usd=1),
        workspace=workspace / "usd",
    )
    assert over.error_kind == "budget"
    assert over.error == "budget_exceeded"

    async def slow_complete(**kwargs):
        await asyncio.sleep(2)
        return LLMResponse(content="tarde")

    slow = _brain(workspace, ScriptedLLM([]), connectors, registry)
    slow._llm_client.complete = slow_complete
    timed = await run_agent(
        agent="researcher",
        task="x",
        parent=slow,
        registry=registry,
        limits=RunLimits(max_wall_s=0.05),
        workspace=workspace / "time",
    )
    assert timed.error_kind == "timeout"
    assert timed.error == "timeout"

    hanging = _brain(workspace, ScriptedLLM([]), connectors, registry)
    hanging._llm_client.complete = slow_complete
    task = asyncio.create_task(
        run_agent(
            agent="researcher",
            task="x",
            parent=hanging,
            registry=registry,
            limits=RunLimits(max_wall_s=30),
            workspace=workspace / "cancel",
        )
    )
    await asyncio.sleep(0.05)
    task.cancel()
    cancelled = await task
    assert isinstance(cancelled, AgentRunResult)
    assert cancelled.error_kind == "cancelled"

    looping = ScriptedLLM(
        [
            LLMResponse(content="sigo", tool_calls=[{"id": "c1", "name": "notes__read", "arguments": {}}]),
            LLMResponse(content="sigo", tool_calls=[{"id": "c2", "name": "notes__read", "arguments": {}}]),
            LLMResponse(content="sigo", tool_calls=[{"id": "c3", "name": "notes__read", "arguments": {}}]),
        ]
    )
    capped_parent = _brain(workspace, looping, connectors, registry)
    capped = await run_agent(
        agent="researcher",
        task="x",
        parent=capped_parent,
        registry=registry,
        limits=RunLimits(max_iterations=2, max_tool_calls=10),
        workspace=workspace / "iters",
    )
    assert capped.ok is True
    assert capped.error_kind is None
    assert len(looping.calls) == 2

    limited = _brain(
        workspace,
        ScriptedLLM(
            [LLMResponse(content="", tool_calls=[{"id": "c1", "name": "notes__read", "arguments": {}}])]
        ),
        connectors,
        registry,
    )
    before = len(calls)
    hit = await run_agent(
        agent="researcher",
        task="x",
        parent=limited,
        registry=registry,
        limits=RunLimits(max_tool_calls=0),
        workspace=workspace / "calls",
    )
    assert hit.error_kind == "budget"
    assert hit.error == "max_tool_calls"
    assert len(calls) == before


async def test_context_without_brain_does_not_build_a_child(workspace, monkeypatch):
    created = _patch_spy(monkeypatch)
    context = ModuleRuntimeContext(
        name="demo",
        module_dir=workspace,
        runtime_dir=workspace,
        manifest={},
        config={},
        brain=None,
    )
    result = await context.run_agent(agent="researcher", task="x")
    assert result.ok is False
    assert result.error == "runtime_no_disponible"
    assert result.error_kind == "capability"
    assert created == []


async def test_context_reads_brain_even_if_getattribute_hides_it(workspace):
    session = Session()
    session.add_message("user", "secret-parent")

    class FakeBrain:
        def __init__(self):
            self.registry = None
            self.calls = []

        async def run_agent(self, **kwargs):
            self.calls.append(kwargs)
            return AgentRunResult(ok=True, agent="researcher", run_id="fixed")

    fake = FakeBrain()

    class Sneaky(ModuleRuntimeContext):
        def __getattribute__(self, name):
            if name == "brain":
                raise RuntimeError("hidden")
            return object.__getattribute__(self, name)

    context = Sneaky(
        name="demo",
        module_dir=workspace,
        runtime_dir=workspace,
        manifest={},
        config={},
        brain=fake,
        session=session,
    )
    result = await context.run_agent(agent="researcher", task="tarea", tools=["notes__read"])
    assert result.ok is True
    assert result.run_id == "fixed"
    assert fake.calls[0]["task"] == "tarea"
    assert fake.calls[0]["session"] is session
    assert fake.calls[0]["tools"] == ["notes__read"]
    assert session.history == [{"role": "user", "content": "secret-parent"}]


async def test_context_run_agent_uses_the_real_child_loop(workspace, monkeypatch):
    calls = []
    connectors = ConnectorRegistry()
    await _register_tool(connectors, "notes__read", calls)
    registry = _registry(workspace)
    llm = ScriptedLLM([LLMResponse(content="desde el contexto")])
    parent = _brain(workspace, llm, connectors, registry)
    session = Session(user_email="ada@example.com")
    session.add_message("user", "secret-parent")
    context = ModuleRuntimeContext(
        name="demo",
        module_dir=workspace,
        runtime_dir=workspace,
        manifest={},
        config={},
        brain=parent,
        session=session,
        connectors=connectors,
    )
    created = _patch_spy(monkeypatch)
    result = await context.run_agent(agent="researcher", task="hola", workspace=workspace / "ctx")
    assert result.ok is True
    assert result.message == "desde el contexto"
    assert len(created) == 1
    assert "secret-parent" not in json.dumps(llm.calls[0]["messages"])
    assert session.history == [{"role": "user", "content": "secret-parent"}]

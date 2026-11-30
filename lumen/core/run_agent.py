"""E6: correr un especialista descubierto como sub-agente.

Una corrida arma un solo Brain hijo, con Session y memoria propias. No escribe
en la sesión del usuario. Las tools son una allowlist (argumento o manifiesto),
no las del padre. Comparte la política, la compuerta y los hooks de auditoría.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import logging
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from lumen.core.confirmation_gate import ConfirmDecision
from lumen.core.memory import Memory
from lumen.core.personality import Personality
from lumen.core.registry import Capability, CapabilityKind
from lumen.core.session import Session
from lumen.core.surfaces import build_render_surface_tool

logger = logging.getLogger("lumen.core.run_agent")

_APPROVAL_ACTIONS = frozenset({"publish", "pay", "delete"})
_IGNORED_ARTIFACTS = {"memory.db", "memory.db-wal", "memory.db-shm", "memory.db-journal"}

_NEO_TOOLS = {
    "neo__read_skill": "Read one installed skill by name.",
    "neo__search_modules": "Search the module catalog.",
    "neo__save_module_setup": "Save setup values for a module.",
    "neo__save_artifact_setup": "Save setup values for an artifact.",
    "neo__check_capability": "Check whether a capability is available.",
}


class BudgetExceeded(Exception):
    """El ``wrap_tool`` (o el presupuesto) corta la corrida antes del handler."""

    def __init__(self, message: str = "budget_exceeded"):
        super().__init__(message)
        self.error = message


@dataclass
class RunLimits:
    """Tope de una corrida. La raíz está en profundidad 0."""

    max_depth: int = 2
    max_tool_calls: int = 40
    max_wall_s: float = 900
    max_iterations: int = 3
    budget_usd: float | None = None


@dataclass
class _RunScope:
    """Limits shared by a run and every run nested under it (via contextvars).

    A tool called by a child can call ``context.run_agent`` again through the
    root brain; this scope is how that nested run still sees its true depth
    and the budget the outermost run has left.
    """

    depth: int
    max_depth: int
    deadline: float
    calls_left: list[int]


_SCOPE: contextvars.ContextVar[_RunScope | None] = contextvars.ContextVar("lumen_run_agent_scope", default=None)


@dataclass
class AgentRunResult:
    """Resultado estructurado. ``workspace`` es la carpeta de esta corrida."""

    ok: bool
    agent: str
    run_id: str
    message: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    error_kind: str | None = None
    workspace: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "agent": self.agent,
            "run_id": self.run_id,
            "message": self.message,
            "tool_calls": self.tool_calls,
            "artifacts": self.artifacts,
            "usage": self.usage,
            "error": self.error,
            "error_kind": self.error_kind,
            "workspace": self.workspace,
        }


def _agent_label(agent: Any) -> str:
    if isinstance(agent, str):
        return agent.strip()
    name = getattr(agent, "name", None)
    if name:
        return str(name)
    if isinstance(agent, dict):
        return str(agent.get("name") or "")
    return ""


def _failure(
    agent: Any,
    *,
    error: str,
    error_kind: str,
    run_id: str = "",
    message: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    artifacts: list[str] | None = None,
    usage: dict[str, Any] | None = None,
    workspace: str = "",
) -> AgentRunResult:
    return AgentRunResult(
        ok=False,
        agent=_agent_label(agent),
        run_id=run_id or uuid.uuid4().hex,
        message=message,
        tool_calls=list(tool_calls or []),
        artifacts=list(artifacts or []),
        usage=dict(usage or {}),
        error=error,
        error_kind=error_kind,
        workspace=workspace,
    )


def _coerce_limits(limits: RunLimits | dict | None) -> RunLimits | AgentRunResult:
    if limits is None:
        return RunLimits()
    if isinstance(limits, RunLimits):
        return limits
    if isinstance(limits, dict):
        allowed = set(RunLimits.__dataclass_fields__)
        try:
            return RunLimits(**{key: value for key, value in limits.items() if key in allowed})
        except (TypeError, ValueError) as exc:
            return _failure("", error=str(exc), error_kind="runtime")
    return _failure("", error="invalid_limits", error_kind="runtime")


def _resolve_agent(agent: Any, registry) -> Capability | None:
    cap: Capability | None = None
    if isinstance(agent, Capability) and agent.kind == CapabilityKind.AGENT:
        cap = agent
    elif isinstance(agent, str) and registry is not None:
        cap = registry.get(CapabilityKind.AGENT, agent.strip())
    else:
        name = _agent_label(agent)
        if name and registry is not None:
            found = registry.get(CapabilityKind.AGENT, name)
            if isinstance(found, Capability):
                cap = found
    if cap is None or not cap.is_ready():
        return None
    return cap


def _allowlist(cap: Capability, tools: list[str] | None) -> list[str]:
    declared = [str(item).strip() for item in ((cap.metadata or {}).get("tools") or []) if str(item).strip()]
    if tools is None:
        return declared
    # ``tools`` can only narrow the manifest, never widen it.
    requested = {str(item).strip() for item in tools if str(item).strip()}
    return [name for name in declared if name in requested]


def _skills_block(registry, names: list[str]) -> str:
    chunks: list[str] = []
    for skill_name in names or []:
        cap = registry.get(CapabilityKind.SKILL, skill_name) if registry is not None else None
        path = (getattr(cap, "metadata", None) or {}).get("path") if cap is not None else None
        if not path:
            continue
        try:
            body = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if body:
            chunks.append(f"## Skill {skill_name}\n{body}")
    return "\n\n".join(chunks)


def _tool_schemas(brain, allow: set[str]) -> list[dict]:
    schemas: list[dict] = []
    seen: set[str] = set()
    for tool in brain.connectors.as_tools() or []:
        function = tool.get("function") or {}
        name = str(function.get("name") or "")
        if name in allow and name not in seen:
            schemas.append(tool)
            seen.add(name)
    if "render_surface" in allow and "render_surface" not in seen:
        surface_tool = build_render_surface_tool(brain.registry)
        if surface_tool is not None:
            schemas.append(surface_tool)
            seen.add("render_surface")
    for name, description in _NEO_TOOLS.items():
        if name in allow and name not in seen:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            )
    return schemas


def _params(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return dict(arguments)
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _action_of(tool_name: str) -> str:
    if "__" in tool_name:
        return tool_name.split("__", 1)[1]
    if "." in tool_name:
        return tool_name.rsplit(".", 1)[-1]
    return ""


def _needs_approval(tool_name: str, action: str) -> bool:
    names = {tool_name.strip().lower(), action.strip().lower()}
    if "__" in tool_name:
        names.add(tool_name.split("__", 1)[1].strip().lower())
    return bool(names & _APPROVAL_ACTIONS)


def _snapshot(root: Path) -> set[str]:
    found: set[str] = set()
    if not root.exists():
        return found
    for path in root.rglob("*"):
        if path.is_file():
            found.add(path.relative_to(root).as_posix())
    return found


def _relativize(value: Any, workspace: Path) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    path = Path(raw)
    try:
        if path.is_absolute():
            return path.resolve().relative_to(workspace.resolve()).as_posix()
        candidate = (workspace / raw).resolve()
        return candidate.relative_to(workspace.resolve()).as_posix()
    except ValueError:
        return None


def _artifacts_from(result: Any, workspace: Path) -> set[str]:
    found: set[str] = set()
    values: list[Any] = []
    if isinstance(result, dict):
        for key in ("artifact", "path"):
            if key in result:
                values.append(result[key])
        extra = result.get("artifacts")
        if isinstance(extra, list):
            values.extend(extra)
    elif isinstance(result, str):
        values.append(result)
    for value in values:
        relative = _relativize(value, workspace)
        if relative and Path(relative).name not in _IGNORED_ARTIFACTS:
            found.add(relative)
    return found


def _collect_artifacts(workspace: Path, before: set[str], results: list[Any]) -> list[str]:
    found = {
        rel
        for rel in _snapshot(workspace) - before
        if Path(rel).name not in _IGNORED_ARTIFACTS
    }
    for result in results:
        found.update(_artifacts_from(result, workspace))
    return sorted(found)


def _add_usage(usage: dict[str, Any], raw: Any) -> None:
    if not isinstance(raw, dict):
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        try:
            usage[key] = int(usage.get(key) or 0) + int(raw.get(key) or 0)
        except (TypeError, ValueError):
            continue
    reported = raw.get("cost", raw.get("total_cost", None))
    if reported is None:
        return
    try:
        usage["cost"] = float(usage.get("cost") or 0) + float(reported)
    except (TypeError, ValueError):
        return


def _over_budget(usage: dict[str, Any], limits: RunLimits) -> bool:
    if limits.budget_usd is None or "cost" not in usage:
        return False
    try:
        return float(usage["cost"]) > float(limits.budget_usd)
    except (TypeError, ValueError):
        return False


def _public_tool_call(call: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(call.get("id") or f"run-{uuid.uuid4().hex[:12]}"),
        "type": "function",
        "function": {
            "name": call.get("name") or "unknown",
            "arguments": json.dumps(params, ensure_ascii=False, default=str),
        },
    }


async def _await_remaining(awaitable, deadline: float):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    return await asyncio.wait_for(awaitable, timeout=remaining)


async def _confirm(brain, tool_name: str, action: str, params: dict[str, Any], *, force: bool = False):
    policy = brain.tool_policy.get_policy(tool_name, action)
    if not force and not brain.tool_policy.requires_confirmation(policy):
        return None
    response = await brain.confirmation_gate.ask(
        tool_name=tool_name,
        action=action,
        risk=policy.risk,
        params=params,
        description=getattr(policy, "description", "") or "",
    )
    return response.decision


async def _execute_tool(brain, name: str, params: dict[str, Any], session: Session):
    if name == "render_surface":
        data = params.get("data") if isinstance(params.get("data"), dict) else {}
        return await brain._render_surface(
            json.dumps({"surface": params.get("surface"), "data": data, "id": params.get("id")})
        )
    dispatch = {
        "neo__read_skill": brain._read_skill,
        "neo__search_modules": brain._search_modules,
        "neo__check_capability": brain._check_capability,
    }
    if name in dispatch:
        return dispatch[name](json.dumps(params))
    if name == "neo__save_module_setup":
        return await brain._save_module_setup(json.dumps(params))
    if name == "neo__save_artifact_setup":
        return await brain._save_artifact_setup(json.dumps(params))
    if brain.connectors.has_tool(name):
        return await brain.connectors.execute_tool(name, params, session=session)
    if "__" in name:
        connector_name, action = name.split("__", 1)
        getter = getattr(brain.connectors, "get", None)
        if callable(getter) and getter(connector_name) is not None:
            return await brain.connectors.execute(connector_name, action, params)
    return {"error": "tool_not_found", "tool": name}


def _spawn_child(parent, registry, personality, memory, resolved_model: str, depth: int):
    from lumen.core.brain import Brain

    child = Brain(
        consciousness=parent.consciousness,
        personality=personality,
        memory=memory,
        connectors=parent.connectors,
        registry=registry,
        catalog=getattr(parent, "catalog", None),
        model=resolved_model,
        flows=[],
        config=dict(getattr(parent, "config", None) or {}),
        llm_client=getattr(parent, "_llm_client", None),
        surface_renderer=getattr(parent, "_surface_renderer", None),
        language=getattr(parent, "language", "en"),
    )
    child.tool_policy = parent.tool_policy
    child.confirmation_gate = parent.confirmation_gate
    child._tool_audit_hooks = parent._tool_audit_hooks
    child.delegation_depth = depth + 1
    # Same workspace ACL as the caller: the child never gets more than it has.
    child.workspace_index = getattr(parent, "workspace_index", None)
    return child


async def run_agent(
    *,
    agent,
    task,
    parent,
    registry,
    tools=None,
    session=None,
    workspace=None,
    limits=None,
    model=None,
    wrap_tool=None,
) -> AgentRunResult:
    """Corre ``agent`` como sub-agente. Todo es keyword-only.

    Si ``parent`` no tiene profundidad suficiente, devuelve ``error_kind=depth``
    sin construir el hijo. La sesión que entra no se modifica.
    """
    run_id = uuid.uuid4().hex
    label = _agent_label(agent)
    coerced = _coerce_limits(limits)
    if isinstance(coerced, AgentRunResult):
        coerced.agent = label
        coerced.run_id = run_id
        return coerced
    limits = coerced

    if parent is None:
        return _failure(agent, error="runtime_no_disponible", error_kind="capability", run_id=run_id)

    scope = _SCOPE.get()
    current_depth = int(getattr(parent, "delegation_depth", 0) or 0)
    max_depth = int(limits.max_depth)
    if scope is not None:
        current_depth = max(current_depth, scope.depth)
        max_depth = min(max_depth, scope.max_depth)
    if current_depth >= max_depth:
        return _failure(agent, error="max_depth", error_kind="depth", run_id=run_id)

    resolved = _resolve_agent(agent, registry)
    if resolved is None:
        return _failure(agent, error="agent_no_disponible", error_kind="capability", run_id=run_id)

    personality_path = str((resolved.metadata or {}).get("personality_path") or "").strip()
    if not personality_path:
        return _failure(agent, error="agent_no_disponible", error_kind="capability", run_id=run_id)
    try:
        personality = Personality(personality_path)
    except Exception:
        logger.warning("run_agent could not load personality for %s", resolved.name)
        return _failure(agent, error="agent_no_disponible", error_kind="capability", run_id=run_id)

    allow = _allowlist(resolved, tools)
    allowset = set(allow)
    resolved_model = str(model or (resolved.metadata or {}).get("model") or getattr(parent, "model", "") or "")
    owned_workspace = workspace is None
    root = Path(workspace) if workspace is not None else Path(tempfile.mkdtemp(prefix=f"lumen-run-{resolved.name}-"))
    root.mkdir(parents=True, exist_ok=True)

    try:
        return await _run_child(
            agent_name=resolved.name,
            task=str(task or ""),
            parent=parent,
            registry=registry,
            personality=personality,
            skills=_skills_block(registry, list((resolved.metadata or {}).get("skills") or [])),
            allowset=allowset,
            session=session,
            workspace=root,
            limits=limits,
            model=resolved_model,
            wrap_tool=wrap_tool,
            run_id=run_id,
            depth=current_depth,
            max_depth=max_depth,
            scope=scope,
        )
    except asyncio.CancelledError:
        return _failure(
            resolved.name,
            error="cancelled",
            error_kind="cancelled",
            run_id=run_id,
            workspace=str(root),
        )
    except BudgetExceeded as exc:
        return _failure(
            resolved.name,
            error=str(exc) or "budget_exceeded",
            error_kind="budget",
            run_id=run_id,
            workspace=str(root),
        )
    except Exception as exc:
        logger.exception("run_agent failed for %s", resolved.name)
        return _failure(
            resolved.name,
            error=str(exc) or "runtime_error",
            error_kind="runtime",
            run_id=run_id,
            workspace="" if owned_workspace else str(root),
        )


async def _run_child(
    *,
    agent_name: str,
    task: str,
    parent,
    registry,
    personality: Personality,
    skills: str,
    allowset: set[str],
    session,
    workspace: Path,
    limits: RunLimits,
    model: str,
    wrap_tool,
    run_id: str,
    depth: int,
    max_depth: int,
    scope: _RunScope | None,
) -> AgentRunResult:
    memory = Memory(workspace / "memory.db")
    await memory.init()
    scope_token = None
    try:
        before = _snapshot(workspace)
        child_session = Session()
        child_session.workspace = str(workspace)
        child_session.metadata = {
            "agent_run_id": run_id,
            "agent": agent_name,
            "parent_session_id": str(getattr(session, "session_id", "") or ""),
        }
        if session is not None:
            child_session.user_email = getattr(session, "user_email", None)
            child_session.team = getattr(session, "team", None)
            child_session.role = getattr(session, "role", None)
            child_session.enabled_skills = list(getattr(session, "enabled_skills", None) or [])
        child_session.add_message("user", task)

        child = _spawn_child(parent, registry, personality, memory, model or parent.model, depth)
        deadline = time.monotonic() + float(limits.max_wall_s)
        if scope is not None:
            deadline = min(deadline, scope.deadline)
            calls_left = scope.calls_left
        else:
            calls_left = [int(limits.max_tool_calls)]
        scope_token = _SCOPE.set(
            _RunScope(depth=depth + 1, max_depth=max_depth, deadline=deadline, calls_left=calls_left)
        )
        usage: dict[str, Any] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        tool_records: list[dict[str, Any]] = []
        raw_results: list[Any] = []
        executed = 0
        last_text = ""

        def pack(*, ok: bool, message: str = "", error: str | None = None, error_kind: str | None = None) -> AgentRunResult:
            return AgentRunResult(
                ok=ok,
                agent=agent_name,
                run_id=run_id,
                message=message,
                tool_calls=list(tool_records),
                artifacts=_collect_artifacts(workspace, before, raw_results),
                usage=dict(usage),
                error=error,
                error_kind=error_kind,
                workspace=str(workspace),
            )

        parts = [personality.as_context().strip()]
        if skills:
            parts.append(skills)
        parts.append(
            "You are a specialist in your own run. "
            "Use only the tools listed. "
            "Do not inherit the user's session history."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "\n\n".join(part for part in parts if part)},
            {"role": "user", "content": task},
        ]
        schemas = _tool_schemas(child, allowset)
        iterations = int(limits.max_iterations)
        if iterations < 1:
            return pack(ok=False, error="max_iterations", error_kind="budget")

        for _iteration in range(iterations):
            if time.monotonic() >= deadline:
                return pack(ok=False, message=last_text, error="timeout", error_kind="timeout")
            options = child._completion_options(purpose="main", tools=schemas or None)
            try:
                response = await _await_remaining(
                    child._llm_client.complete(
                        model=options.get("model") or child.model,
                        messages=messages,
                        tools=options.get("tools"),
                        temperature=options.get("temperature", 0.7),
                        max_tokens=options.get("max_tokens", 1024),
                    ),
                    deadline,
                )
            except (asyncio.TimeoutError, TimeoutError):
                return pack(ok=False, message=last_text, error="timeout", error_kind="timeout")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                return pack(ok=False, message=last_text, error=str(exc), error_kind="runtime")

            _add_usage(usage, getattr(response, "usage", None))
            if _over_budget(usage, limits):
                return pack(ok=False, message=getattr(response, "content", "") or last_text, error="budget_exceeded", error_kind="budget")

            calls = list(getattr(response, "tool_calls", None) or [])
            content = str(getattr(response, "content", "") or "")
            if content:
                last_text = content
            if not calls:
                if content:
                    child_session.add_message("assistant", content)
                return pack(ok=True, message=content or last_text)

            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [_public_tool_call(call, _params(call.get("arguments"))) for call in calls],
                }
            )
            for call in calls:
                if time.monotonic() >= deadline:
                    return pack(ok=False, message=last_text, error="timeout", error_kind="timeout")
                name = str(call.get("name") or "unknown")
                params = _params(call.get("arguments"))
                call_id = str(call.get("id") or f"run-{uuid.uuid4().hex[:12]}")
                if name not in allowset:
                    record = {"name": name, "error": "tool_not_allowed"}
                    tool_records.append(record)
                    messages.append(
                        {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"error": "tool_not_allowed"})}
                    )
                    continue

                action = _action_of(name)
                acl_allowed, acl_reason = child._is_tool_allowed_for_session(
                    tool_name=name, action=action, session=child_session
                )
                acl_denial = None if acl_allowed else f"Denied by workspace ACL ({acl_reason})"
                if acl_denial is None:
                    acl_denial = child._check_skill_acl(name, child_session.user_email or "")
                if acl_denial:
                    tool_records.append({"name": name, "error": acl_denial})
                    messages.append(
                        {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"error": acl_denial})}
                    )
                    continue

                # The model never supplies its own approval: drop anything it
                # sent and route publish/pay/delete through the shared gate.
                params.pop("approval_id", None)
                sensitive = _needs_approval(name, action)
                if sensitive and not child.confirmation_gate.has_handler:
                    tool_records.append({"name": name, "error": "approval_required"})
                    messages.append(
                        {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"error": "approval_required"})}
                    )
                    continue
                try:
                    decision = await _await_remaining(
                        _confirm(child, name, action, params, force=sensitive), deadline
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    return pack(ok=False, message=last_text, error="timeout", error_kind="timeout")
                if decision is not None and decision not in (ConfirmDecision.APPROVED, ConfirmDecision.AUTO_APPROVED):
                    tool_records.append({"name": name, "error": "confirmation_rejected"})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": json.dumps({"error": "confirmation_rejected"}),
                        }
                    )
                    continue
                if executed >= int(limits.max_tool_calls) or calls_left[0] <= 0:
                    return pack(ok=False, message=last_text, error="max_tool_calls", error_kind="budget")
                executed += 1
                calls_left[0] -= 1

                async def _call_handler(name: str = name, params: dict[str, Any] = params):
                    return await _execute_tool(child, name, params, child_session)

                started = time.perf_counter()
                tool_error = ""
                try:
                    if wrap_tool is not None:
                        outcome = wrap_tool(name, dict(params), _call_handler)
                        if inspect.isawaitable(outcome):
                            outcome = await _await_remaining(outcome, deadline)
                    else:
                        outcome = await _await_remaining(_call_handler(), deadline)
                except BudgetExceeded:
                    raise
                except (asyncio.TimeoutError, TimeoutError):
                    return pack(ok=False, message=last_text, error="timeout", error_kind="timeout")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    tool_error = str(exc)
                    outcome = {"error": tool_error}
                raw_results.append(outcome)
                if tool_error:
                    tool_records.append({"name": name, "error": tool_error})
                else:
                    tool_records.append({"name": name, "result": outcome})
                await child._emit_tool_audit_event(
                    tool_name=name,
                    action=action,
                    params=params,
                    result=outcome,
                    error=tool_error,
                    started_at=started,
                    session=child_session,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(outcome, ensure_ascii=False, default=str),
                    }
                )

        if last_text:
            child_session.add_message("assistant", last_text)
        return pack(ok=True, message=last_text)
    finally:
        if scope_token is not None:
            _SCOPE.reset(scope_token)
        try:
            await memory.close()
        except Exception:
            logger.debug("run_agent memory close failed", exc_info=True)

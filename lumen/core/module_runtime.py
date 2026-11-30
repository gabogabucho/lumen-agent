"""Runtime hooks for installed x-lumen modules."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import logging
import os
import shutil
import sys

logger = logging.getLogger(__name__)
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from lumen.core.connectors import ConnectorRegistry
from lumen.core.memory import Memory
from lumen.core.module_manifest import (
    load_module_manifest,
    parse_capabilities,
    resolve_capability_paths,
)


@dataclass(frozen=True)
class InboundHookEvent:
    """Normalized pre-route event for official inbound channel hooks."""

    channel: str
    sender_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    message_type: str | None = None
    source: str | None = None


@dataclass(frozen=True)
class HookResult:
    """Normalized hook result. Unknown/malformed output is pass-through."""

    action: str = "pass_through"
    response: str | None = None
    reply_mode: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_hook_result(value: Any) -> HookResult:
    if isinstance(value, HookResult):
        action = value.action if value.action in {"consume", "pass_through"} else "pass_through"
        reply_mode = value.reply_mode if value.reply_mode in {"text", "voice", "both", None} else None
        metadata = value.metadata if isinstance(value.metadata, dict) else {}
        return HookResult(action=action, response=value.response, reply_mode=reply_mode, metadata=metadata)
    if not isinstance(value, dict):
        return HookResult(action="pass_through")
    action = str(value.get("action") or "pass_through").strip().lower()
    if action not in {"consume", "pass_through"}:
        action = "pass_through"
    response = value.get("response")
    response_text = str(response) if response not in {None, ""} else None
    reply_mode = value.get("reply_mode")
    reply_mode_text = str(reply_mode).strip().lower() if reply_mode else None
    if reply_mode_text not in {"text", "voice", "both", None}:
        reply_mode_text = None
    metadata = value.get("metadata") if isinstance(value.get("metadata"), dict) else {}
    return HookResult(action=action, response=response_text, reply_mode=reply_mode_text, metadata=metadata)


class CapabilityPathInjector:
    """Context manager that temporarily prepends capability parent dirs to ``sys.path``.

    Capabilities are installed as individual files or packages under a shared
    root (e.g. ``~/.lumen/capabilities/<name>/``).  To make them importable
    by their name, the *parent* directory of each capability path is added to
    ``sys.path``.

    Restores ``sys.path`` in-place on exit to avoid side effects on
    references held by other modules.  Also removes any capability
    modules that were imported during the context from ``sys.modules``
    to enforce isolation between modules.
    """

    def __init__(self, capability_paths: list[Path]) -> None:
        self.capability_paths = [str(p.resolve()) for p in capability_paths]
        self._original_path: list[str] = []
        self._original_modules: set[str] = set()

    def __enter__(self) -> CapabilityPathInjector:
        self._original_path = sys.path[:]
        self._original_modules = set(sys.modules.keys())
        # Add the parent directory of each capability so the capability
        # file/package can be imported by its basename.
        parents = {str(Path(p).parent) for p in self.capability_paths}
        for p_str in sorted(parents):
            if p_str not in sys.path:
                sys.path.insert(0, p_str)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        sys.path[:] = self._original_path
        # Best-effort cleanup of capability modules from sys.modules
        new_modules = set(sys.modules.keys()) - self._original_modules
        for mod_name in list(new_modules):
            mod = sys.modules.get(mod_name)
            if mod is None:
                continue
            mod_file = getattr(mod, "__file__", None)
            if mod_file and any(
                str(mod_file).startswith(p) for p in self.capability_paths
            ):
                sys.modules.pop(mod_name, None)
        return None


@dataclass
class ModuleRuntimeContext:
    name: str
    module_dir: Path
    runtime_dir: Path
    manifest: dict[str, Any]
    config: dict[str, Any]
    connectors: ConnectorRegistry | None = None
    memory: Memory | None = None
    lumen_dir: Path | None = None
    brain: Any = None
    registered_tools: list[str] = field(default_factory=list)
    _schedule_unregisters: list = field(default_factory=list)
    inbox: Any = None
    #: Optional session to bind proactive messages/system events to. Hosts
    #: that act outside a chat turn can pass a session explicitly per call.
    session: Any = None
    _broadcast_callback: Any = None
    _inbound_hooks: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    async def broadcast_event(self, event_type: str, payload: dict) -> int:
        if self._broadcast_callback is not None:
            return await self._broadcast_callback(event_type, payload)
        return 0

    async def notify(
        self,
        text: str,
        kind: str = "assistant",
        persist: bool = True,
        channel: str | None = None,
        *,
        session: Any = None,
    ) -> int:
        """Emit a proactive assistant/system message to live channels.

        The module does not know the transport: the Brain fans the message out
        to every registered message sink (web chat, Telegram, a product bus,
        ...). Returns how many recipients received it. Missing sinks, memory
        or session are non-fatal.
        """
        text_value = str(text or "").strip()
        if not text_value:
            return 0
        target_session = session if session is not None else self.session

        notifier = getattr(self.brain, "notify", None)
        if callable(notifier):
            try:
                return await notifier(
                    text_value,
                    kind=kind,
                    persist=persist,
                    channel=channel,
                    session=target_session,
                )
            except Exception:
                logger.exception("proactive notify failed; continuing without it")

        delivered = 0
        if self._broadcast_callback is not None:
            try:
                delivered = await self._broadcast_callback(
                    "proactive_message",
                    {"text": text_value, "kind": kind, "channel": channel},
                )
                if not isinstance(delivered, int):
                    delivered = 1 if delivered else 0
            except Exception:
                logger.exception("proactive broadcast failed")
                delivered = 0

        if persist and self.memory is not None:
            try:
                await self._persist_notify_fallback(
                    text_value, kind, channel, target_session
                )
            except Exception:
                logger.exception("proactive notify persistence failed")

        return delivered

    async def _persist_notify_fallback(
        self,
        text: str,
        kind: str,
        channel: str | None,
        session: Any,
    ) -> None:
        role = "system" if str(kind).lower() == "system" else "assistant"
        if session is not None:
            session.add_message(role, text)
            session_id = getattr(session, "session_id", None)
            if session_id:
                await self.memory.save_conversation_turn(
                    str(session_id),
                    role,
                    text,
                    allow_system=role == "system",
                )
            return
        save = getattr(self.memory, "save_proactive_message", None)
        if callable(save):
            await save(content=text, role=role, scope_key="*", channel=channel)

    async def record_system_event(
        self,
        text: str,
        scope: str = "session",
        category: str = "system",
        importance: float = 0.5,
        key: str | None = None,
        *,
        session: Any = None,
    ) -> dict | None:
        """Persist a durable system fact the Brain injects into future prompts.

        ``scope`` is ``session``, ``user`` or ``global``. Supplying ``key``
        makes the fact updatable: the same key replaces the previous text.
        """
        text_value = str(text or "").strip()
        if not text_value:
            return None
        target_session = session if session is not None else self.session

        recorder = getattr(self.brain, "record_system_event", None)
        if callable(recorder):
            try:
                return await recorder(
                    text_value,
                    scope=scope,
                    category=category,
                    importance=importance,
                    key=key,
                    session=target_session,
                )
            except Exception:
                logger.exception("record_system_event failed; continuing")

        if self.memory is None:
            return None
        save = getattr(self.memory, "save_system_event", None)
        if not callable(save):
            return None
        scope_value = str(scope or "session").strip().lower()
        if scope_value not in {"session", "user", "global"}:
            scope_value = "session"
        try:
            return await save(
                scope=scope_value,
                scope_key=self._scope_key_for(scope_value, target_session),
                text=text_value,
                category=str(category or "system"),
                importance=float(importance),
                key=key,
            )
        except Exception:
            logger.exception("record_system_event persistence failed")
            return None

    async def delete_system_event(
        self,
        key: str,
        *,
        scope: str | None = None,
        session: Any = None,
    ) -> bool:
        """Delete durable system events by key (across scopes if omitted)."""
        if not key:
            return False
        target_session = session if session is not None else self.session

        deleter = getattr(self.brain, "delete_system_event", None)
        if callable(deleter):
            try:
                return await deleter(key, scope=scope, session=target_session)
            except Exception:
                logger.exception("delete_system_event failed; continuing")

        if self.memory is None:
            return False
        delete = getattr(self.memory, "delete_system_event", None)
        if not callable(delete):
            return False
        scope_value = None
        scope_key = None
        if scope is not None:
            scope_value = str(scope).strip().lower()
            if scope_value not in {"session", "user", "global"}:
                scope_value = "session"
            scope_key = self._scope_key_for(scope_value, target_session)
        try:
            return await delete(key=key, scope=scope_value, scope_key=scope_key)
        except Exception:
            logger.exception("delete_system_event persistence failed")
            return False

    @staticmethod
    def _scope_key_for(scope: str, session: Any) -> str:
        workspace = str(getattr(session, "workspace", "") or "").strip() or "default"
        if scope == "global":
            return f"global:{workspace}"
        if scope == "user":
            team = str(getattr(session, "team", "") or "").strip() or "no-team"
            email = (
                str(getattr(session, "user_email", "") or "").strip().lower()
                or "anon"
            )
            return f"user:{workspace}:{team}:{email}"
        if session is None:
            return "*"
        # Mirrors Brain._scoped_session_id without importing Brain here.
        role = str(getattr(session, "role", "") or "").strip().lower()
        team = str(getattr(session, "team", "") or "").strip() or "no-team"
        email = (
            str(getattr(session, "user_email", "") or "").strip().lower() or "anon"
        )
        raw = getattr(session, "session_id", "") or ""
        if role == "admin":
            return f"global:{workspace}:{raw}"
        if role == "team_admin":
            return f"team:{workspace}:{team}:{raw}"
        if role:
            return f"user:{workspace}:{team}:{email}:{raw}"
        return str(raw) if raw else "*"

    def ensure_runtime_dir(self) -> Path:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        return self.runtime_dir

    def read_runtime_state(self) -> dict[str, Any]:
        state_path = self.runtime_dir / "runtime.json"
        if not state_path.exists():
            return {}
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def write_runtime_state(self, payload: dict[str, Any]) -> None:
        self.ensure_runtime_dir()
        state_path = self.runtime_dir / "runtime.json"
        state_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )

    def resolve_setting(self, key: str, env_name: str | None = None) -> str | None:
        module_settings = ((self.config or {}).get("modules") or {}).get(self.name, {})
        if key in module_settings and module_settings[key] not in {None, ""}:
            return str(module_settings[key])
        module_secrets = ((self.config or {}).get("secrets") or {}).get(self.name, {})
        if env_name and env_name in module_secrets and module_secrets[env_name] not in {None, ""}:
            return str(module_secrets[env_name])
        if key in module_secrets and module_secrets[key] not in {None, ""}:
            return str(module_secrets[key])
        if env_name:
            env_value = os.environ.get(env_name)
            if env_value:
                return env_value
        return None

    def register_tool(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self.connectors is None:
            raise RuntimeError("Connectors registry not available")
        self.connectors.register_tool(name, description, parameters, handler, metadata)
        if name not in self.registered_tools:
            self.registered_tools.append(name)

    def register_tool_policy(
        self,
        tool_name: str,
        action: str = "",
        *,
        risk: str,
        confirm_required: bool,
        description: str = "",
    ) -> None:
        """Declare a tool's policy in the Brain used by the confirmation gate.

        ``Brain._check_tool_confirmation`` reads ``brain.tool_policy``
        (brain.py:241), so modules declare there instead of owning a policy.
        """
        policy = getattr(self.brain, "tool_policy", None)
        if policy is None:
            raise RuntimeError("Brain tool policy not available")
        policy.upsert_entry(
            tool_name,
            action,
            risk=risk,
            confirm_required=confirm_required,
            description=description,
        )

    def unregister_registered_tools(self) -> None:
        if self.connectors is None:
            self.unregister_schedule_handlers()
            return
        for tool_name in list(self.registered_tools):
            self.connectors.unregister_tool(tool_name)
        self.registered_tools.clear()
        self.unregister_schedule_handlers()

    def unregister_schedule_handlers(self) -> None:
        for unregister in list(self._schedule_unregisters):
            try:
                unregister()
            except Exception:
                logger.debug("schedule handler unregister failed", exc_info=True)
        self._schedule_unregisters.clear()

    def register_inbound_hook(self, channel: str, handler, *, timeout_seconds: float | None = None):
        """Register an official ordered pre-route hook for a channel.

        Integrations such as Ambar should use this API instead of monkey-patching
        channel connectors. The returned token unregisters the hook.
        """
        channel_id = str(channel or "").strip().lower()
        if not channel_id:
            raise ValueError("channel is required")
        item = {"handler": handler, "timeout_seconds": timeout_seconds}
        self._inbound_hooks.setdefault(channel_id, []).append(item)

        def _unregister() -> None:
            hooks = self._inbound_hooks.get(channel_id) or []
            if item in hooks:
                hooks.remove(item)

        return _unregister

    async def invoke_inbound_hooks(self, event: InboundHookEvent, *, timeout_seconds: float | None = None) -> HookResult:
        """Invoke hooks in order; first consume wins, all failures pass through."""
        channel_id = str(event.channel or "").strip().lower()
        hooks = list(self._inbound_hooks.get(channel_id) or [])
        merged_metadata: dict[str, Any] = {}
        for hook in hooks:
            handler = hook.get("handler")
            timeout = hook.get("timeout_seconds") or timeout_seconds
            try:
                result = handler(event)
                if inspect.isawaitable(result):
                    if timeout:
                        result = await asyncio.wait_for(result, timeout=float(timeout))
                    else:
                        result = await result
            except Exception:
                logger.exception("inbound hook failed for channel %s; passing through", channel_id)
                continue
            normalized = normalize_hook_result(result)
            if normalized.metadata:
                merged_metadata.update(normalized.metadata)
            if normalized.action == "consume":
                return HookResult(
                    action="consume",
                    response=normalized.response,
                    reply_mode=normalized.reply_mode,
                    metadata=merged_metadata,
                )
        return HookResult(action="pass_through", metadata=merged_metadata)

    async def run_agent(
        self,
        *,
        agent,
        task,
        tools=None,
        limits=None,
        workspace=None,
        wrap_tool=None,
    ):
        """Run a specialist through this module's Brain. Keyword-only.

        ``brain`` is read with ``object.__getattribute__`` so a subclass that
        hides the attribute still cannot skip the runtime. No Brain means no
        child is built.
        """
        brain = object.__getattribute__(self, "brain")
        runner = getattr(brain, "run_agent", None) if brain is not None else None
        if not callable(runner):
            import uuid

            from lumen.core.run_agent import AgentRunResult

            label = agent.strip() if isinstance(agent, str) else str(getattr(agent, "name", "") or "")
            return AgentRunResult(
                ok=False,
                agent=label,
                run_id=uuid.uuid4().hex,
                error="runtime_no_disponible",
                error_kind="capability",
            )
        return await runner(
            agent=agent,
            task=task,
            tools=tools,
            limits=limits,
            workspace=workspace,
            wrap_tool=wrap_tool,
            session=self.session,
            registry=getattr(brain, "registry", None),
        )

    def register_schedule_handler(self, kind: str, handler):
        """Register ``handler`` for scheduler jobs of ``kind``.

        The token removes it from this context and from the Brain registry.
        Handlers can be registered even when the scheduler module is not
        running; nothing fires until that loop is active. ``reminder`` is
        reserved and raises.
        """
        from lumen.core.schedule import ScheduleHandlerRegistry

        local = getattr(self, "schedule_handlers", None)
        if not isinstance(local, ScheduleHandlerRegistry):
            local = ScheduleHandlerRegistry()
            self.schedule_handlers = local
        owner = str(getattr(self, "name", "") or "")
        unregister_local = local.register(kind, handler, owner=owner)

        brain = object.__getattribute__(self, "brain")
        shared = getattr(brain, "schedule_handlers", None) if brain is not None else None
        unregister_shared = None
        if isinstance(shared, ScheduleHandlerRegistry) and shared is not local:
            try:
                unregister_shared = shared.register(kind, handler, owner=owner)
            except Exception:
                unregister_local()
                raise

        def unregister() -> None:
            unregister_local()
            if unregister_shared is not None:
                unregister_shared()
            if unregister in self._schedule_unregisters:
                self._schedule_unregisters.remove(unregister)

        self._schedule_unregisters.append(unregister)
        return unregister

    async def render_surface_data(self, surface, data, id=None):
        """Push data to an open surface through the Brain renderer.

        Without a Brain, or if the Brain has no ``render_surface_data``, the
        result is ``surface_unavailable`` and nothing is drawn.
        """
        brain = object.__getattribute__(self, "brain")
        renderer = getattr(brain, "render_surface_data", None) if brain is not None else None
        if not callable(renderer):
            from lumen.core.surfaces import RenderResult

            echoed = id if isinstance(id, str) and id.strip() else None
            return RenderResult(ok=False, id=echoed, reason="surface_unavailable")
        return await renderer(surface, data, id=id)


def _load_runtime_module(
    module_dir: Path,
    name: str,
    *,
    capability_paths: list[Path] | None = None,
) -> ModuleType | None:
    connector_path = module_dir / "connector.py"
    if not connector_path.exists():
        return None

    spec = importlib.util.spec_from_file_location(
        f"lumen_module_{name.replace('-', '_')}", connector_path
    )
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    with CapabilityPathInjector(capability_paths or []):
        spec.loader.exec_module(module)
    return module


def _build_context(
    *,
    name: str,
    module_dir: Path,
    runtime_root: Path,
    config: dict[str, Any] | None,
    connectors: ConnectorRegistry | None = None,
    memory: Memory | None = None,
    lumen_dir: Path | None = None,
    brain: Any = None,
    inbox: Any = None,
    broadcast_callback: Any = None,
) -> ModuleRuntimeContext:
    _, manifest = load_module_manifest(module_dir)
    return ModuleRuntimeContext(
        name=name,
        module_dir=module_dir,
        runtime_dir=runtime_root / name,
        manifest=manifest,
        config=config or {},
        connectors=connectors,
        memory=memory,
        lumen_dir=lumen_dir,
        brain=brain,
        inbox=inbox,
        _broadcast_callback=broadcast_callback,
    )


def _resolve_module_capability_paths(
    module_dir: Path,
    *,
    lumen_dir: Path | None = None,
    pkg_dir: Path | None = None,
) -> list[Path]:
    """Resolve capability paths for a single module directory."""
    _, manifest = load_module_manifest(module_dir)
    cap_names = parse_capabilities(manifest)
    return resolve_capability_paths(cap_names, lumen_dir=lumen_dir, pkg_dir=pkg_dir)


def run_module_install_hook(
    *,
    name: str,
    module_dir: Path,
    runtime_root: Path,
    config: dict[str, Any] | None = None,
    lumen_dir: Path | None = None,
) -> None:
    caps = _resolve_module_capability_paths(
        module_dir, lumen_dir=lumen_dir, pkg_dir=None
    )
    module = _load_runtime_module(module_dir, name, capability_paths=caps)
    if module is None or not hasattr(module, "install"):
        return

    context = _build_context(
        name=name,
        module_dir=module_dir,
        runtime_root=runtime_root,
        config=config,
        lumen_dir=lumen_dir,
    )
    context.ensure_runtime_dir()
    module.install(context)


def run_module_uninstall_hook(
    *,
    name: str,
    module_dir: Path,
    runtime_root: Path,
    config: dict[str, Any] | None = None,
    lumen_dir: Path | None = None,
) -> None:
    caps = _resolve_module_capability_paths(
        module_dir, lumen_dir=lumen_dir, pkg_dir=None
    )
    module = _load_runtime_module(module_dir, name, capability_paths=caps)
    context = _build_context(
        name=name,
        module_dir=module_dir,
        runtime_root=runtime_root,
        config=config,
        lumen_dir=lumen_dir,
    )
    if module is not None and hasattr(module, "uninstall"):
        module.uninstall(context)
    shutil.rmtree(context.runtime_dir, ignore_errors=True)


def run_module_configure_hook(
    *,
    name: str,
    module_dir: Path,
    runtime_root: Path,
    config: dict[str, Any] | None = None,
    lumen_dir: Path | None = None,
) -> None:
    """Run the on_configure lifecycle hook for a module.

    Called when module secrets/config are saved. Module can define
    ``configure(context)`` in its connector.py to react (e.g. test
    API connection, validate tokens).

    Errors are logged but do NOT propagate — secrets are still saved.
    """
    caps = _resolve_module_capability_paths(
        module_dir, lumen_dir=lumen_dir, pkg_dir=None
    )
    module = _load_runtime_module(module_dir, name, capability_paths=caps)
    if module is None or not hasattr(module, "configure"):
        return

    context = _build_context(
        name=name,
        module_dir=module_dir,
        runtime_root=runtime_root,
        config=config,
        lumen_dir=lumen_dir,
    )
    try:
        module.configure(context)
    except Exception as exc:
        logger.warning("on_configure hook failed for %s: %s", name, exc)


@dataclass
class LoadedModuleRuntime:
    module: ModuleType
    context: ModuleRuntimeContext
    state: Any = None


class ModuleRuntimeManager:
    def __init__(
        self,
        *,
        pkg_dir: Path,
        lumen_dir: Path,
        config: dict[str, Any],
        connectors: ConnectorRegistry,
        memory: Memory,
        brain: Any = None,
        broadcast_callback: Any = None,
    ):
        self.pkg_dir = pkg_dir
        self.lumen_dir = lumen_dir
        self.runtime_root = lumen_dir / "modules"
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.connectors = connectors
        self.memory = memory
        self.brain = brain
        self._broadcast_callback = broadcast_callback
        self._loaded: dict[str, LoadedModuleRuntime] = {}
        self._inbound_hooks: dict[str, list[dict[str, Any]]] = {}

    def set_broadcast_callback(self, callback) -> None:
        self._broadcast_callback = callback

    def register_inbound_hook(self, channel: str, handler, *, timeout_seconds: float | None = None):
        context = ModuleRuntimeContext(
            name="runtime-manager",
            module_dir=self.pkg_dir,
            runtime_dir=self.runtime_root,
            manifest={},
            config=self.config,
            _inbound_hooks=self._inbound_hooks,
        )
        return context.register_inbound_hook(channel, handler, timeout_seconds=timeout_seconds)

    async def invoke_inbound_hooks(self, event: InboundHookEvent, *, timeout_seconds: float | None = None) -> HookResult:
        context = ModuleRuntimeContext(
            name="runtime-manager",
            module_dir=self.pkg_dir,
            runtime_dir=self.runtime_root,
            manifest={},
            config=self.config,
            _inbound_hooks=self._inbound_hooks,
        )
        return await context.invoke_inbound_hooks(event, timeout_seconds=timeout_seconds)

    async def sync(self) -> None:
        module_roots = [self.runtime_root, self.pkg_dir / "modules"]
        installed_names: set[str] = set()

        for modules_dir in module_roots:
            if not modules_dir.exists():
                logger.debug("Module directory does not exist: %s", modules_dir)
                continue
            logger.info("Scanning modules in %s", modules_dir)
            for module_dir in modules_dir.iterdir():
                if not module_dir.is_dir() or module_dir.name.startswith("_"):
                    continue
                manifest_path, manifest = load_module_manifest(module_dir)
                if manifest_path is None:
                    logger.debug("No manifest found in %s — skipping", module_dir)
                    continue
                name = str(manifest.get("name") or module_dir.name)
                if name in installed_names:
                    continue
                installed_names.add(name)
                logger.info("Found module %s in %s", name, module_dir)
                if name not in self._loaded:
                    await self._activate(name, module_dir)
                else:
                    logger.debug("Module %s already loaded", name)

        for name in list(self._loaded):
            if name not in installed_names:
                await self.unload(name)

    async def unload(self, name: str) -> None:
        loaded = self._loaded.pop(name, None)
        if loaded is None:
            return

        # Remove this module's capability paths from runtime config
        self.config.get("_capability_paths", {}).pop(name, None)
        self.connectors.set_runtime_config(self.config)

        module = loaded.module
        try:
            if hasattr(module, "deactivate"):
                result = module.deactivate(loaded.context, loaded.state)
                if inspect.isawaitable(result):
                    await result
        finally:
            loaded.context.unregister_registered_tools()

    async def close(self) -> None:
        for name in list(self._loaded):
            await self.unload(name)

    async def _activate(self, name: str, module_dir: Path) -> None:
        caps = _resolve_module_capability_paths(
            module_dir, lumen_dir=self.lumen_dir, pkg_dir=self.pkg_dir
        )
        if caps:
            self.config.setdefault("_capability_paths", {})[name] = [
                str(p) for p in caps
            ]
            self.connectors.set_runtime_config(self.config)

        module = _load_runtime_module(module_dir, name, capability_paths=caps)
        if module is None:
            logger.warning(
                "Module %s in %s has no connector.py — skipping activation",
                name, module_dir,
            )
            return
        if not hasattr(module, "activate"):
            logger.warning(
                "Module %s in %s has no activate() function — skipping activation",
                name, module_dir,
            )
            return

        context = _build_context(
            name=name,
            module_dir=module_dir,
            runtime_root=self.runtime_root,
            config=self.config,
            connectors=self.connectors,
            memory=self.memory,
            lumen_dir=self.lumen_dir,
            brain=self.brain,
            inbox=getattr(self.brain, "inbox", None) if self.brain else None,
            broadcast_callback=self._broadcast_callback,
        )
        context._inbound_hooks = self._inbound_hooks
        context.ensure_runtime_dir()

        try:
            result = module.activate(context)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            logger.exception(
                "Failed to activate module %s from %s: %s",
                name, module_dir, exc,
            )
            context.unregister_registered_tools()
            return

        self._loaded[name] = LoadedModuleRuntime(
            module=module, context=context, state=result
        )

        # Gateway modules: detect from manifest and wire to inbox automatically.
        # The module only needs to implement send() and push incoming messages
        # to context.inbox. The framework handles adapter registration and
        # inbox consumer routing.
        gateway_cfg = _gateway_config(context.manifest)
        send_fn = getattr(result, "send", None) or getattr(module, "send", None)
        has_send = send_fn is not None and callable(send_fn)

        if gateway_cfg and context.inbox is not None:
            channel_id = gateway_cfg["channel"]
            if has_send:
                context.inbox.register_adapter(channel_id, send_fn)
            _start_gateway_inbox_watcher(name, channel_id, context)
        elif has_send and context.inbox is not None:
            # Module has send() and inbox but no gateway declaration —
            # derive channel from module name and auto-register.
            channel_id = _derive_channel_id(name, context.manifest)
            logger.warning(
                "Module %s has send() and inbox access but no x-lumen.gateway "
                "in manifest. Auto-registering adapter for channel '%s'. "
                "Add gateway.channel to the manifest to suppress this warning.",
                name,
                channel_id,
            )
            context.inbox.register_adapter(channel_id, send_fn)


def _gateway_config(manifest: dict[str, Any] | None) -> dict[str, str] | None:
    """Extract gateway declaration from a module manifest, if present."""
    if not isinstance(manifest, dict):
        return None
    x_lumen = manifest.get("x-lumen") or manifest.get("x_lumen") or {}
    if not isinstance(x_lumen, dict):
        return None
    gateway = x_lumen.get("gateway")
    if not isinstance(gateway, dict) or not gateway.get("channel"):
        return None
    return {"channel": str(gateway["channel"])}


def _derive_channel_id(module_name: str, manifest: dict | None) -> str:
    """Derive a channel ID from the module name when no gateway is declared.

    Tries the manifest display_name first, then extracts from the module name
    (e.g. "x-lumen-comunicacion-telegram" → "telegram").
    """
    if isinstance(manifest, dict):
        display = manifest.get("display_name", "")
        if display:
            return display.lower().strip().replace(" ", "-")
    parts = module_name.split("-")
    return parts[-1] if parts else module_name


def _start_gateway_inbox_watcher(
    module_name: str, channel_id: str, context: ModuleRuntimeContext
) -> None:
    """Watch the module's inbox.jsonl and push new lines to the unified inbox.

    Gateway modules write incoming messages to their runtime_dir/inbox.jsonl
    as JSONL — one JSON object per line. This watcher tails that file and
    pushes each new entry to the unified Inbox, where the consumer routes
    it through brain.think().

    This is a bridge pattern: modules stay simple (write to file), the
    framework handles the routing. When modules are updated to push to
    context.inbox directly, this watcher becomes unnecessary.
    """
    inbox = context.inbox
    if inbox is None:
        logger.warning("No inbox for gateway module %s — incoming messages will not be routed", module_name)
        return

    from lumen.core.inbox import IncomingMessage

    inbox_path = context.runtime_dir / "inbox.jsonl"
    inbox_path.parent.mkdir(parents=True, exist_ok=True)
    if not inbox_path.exists():
        inbox_path.touch()

    async def _watch():
        offset = inbox_path.stat().st_size
        logger.info("Inbox watcher started for %s, initial offset=%d", module_name, offset)
        while True:
            await asyncio.sleep(1)
            try:
                new_size = inbox_path.stat().st_size
            except OSError:
                break
            if new_size <= offset:
                continue
            logger.info("New data detected: offset=%d new_size=%d", offset, new_size)
            with inbox_path.open("r", encoding="utf-8") as f:
                f.seek(offset)
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    sender_id = str(entry.get("chat_id") or entry.get("sender_id") or "")
                    text = str(entry.get("text") or "")
                    if sender_id and text:
                        await inbox.push(
                            IncomingMessage(
                                channel=channel_id,
                                sender_id=sender_id,
                                text=text,
                                metadata=entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {},
                                message_type=str(entry.get("message_type") or "") or None,
                                source=str(entry.get("source") or "") or None,
                            )
                        )
                offset = f.tell()

    import asyncio

    asyncio.create_task(_watch(), name=f"gateway-watcher-{module_name}")

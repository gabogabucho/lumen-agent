"""Brain (the Mind) — HOW Lumen thinks. The context assembler.

The brain is NOT intelligent. The LLM is intelligent. The brain assembles
the right context and lets the LLM decide everything.

The brain combines three sources into one prompt:
  - Consciousness (who I am — immutable soul)
  - Personality (who I am in this context — swappable)
  - Body/Registry (what I have — discovered at startup)
  - Awareness (what just changed in my body)
  + Active flow, memories, conversation history
"""

import asyncio
import inspect
import json
import logging
import os
import re
import string
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable
from types import SimpleNamespace

import yaml

from lumen.core.artifact_setup import parse_artifact_action
from lumen.core.llm_client import LLMClient, LLMResponse, build_llm_client
from lumen.core.awareness import CapabilityAwareness
from lumen.core.catalog import Catalog
from lumen.core.connectors import ConnectorRegistry
from lumen.core.consciousness import Consciousness
from lumen.core.memory import Memory
from lumen.core.personality import Personality
from lumen.core.registry import CapabilityKind, Registry
from lumen.core.model_router import ModelRouter, ModelRouterConfig
from lumen.core.provider_health import ProviderHealthTracker
from lumen.core.schedule import ScheduleHandlerRegistry
from lumen.core.surfaces import build_render_surface_tool, execute_render_surface
from lumen.core.tool_policy import ToolPolicy, ToolRisk
from lumen.core.confirmation_gate import ConfirmationGate, ConfirmDecision
from lumen.core.session import Session
from lumen.core.distiller import SessionDistiller


logger = logging.getLogger(__name__)


@dataclass
class ToolAuditEvent:
    """A single tool execution, observable by external auditors."""

    tool_name: str
    action: str
    params: dict[str, Any]
    result: Any = None
    error: str = ""
    duration_ms: float = 0.0
    session_id: str = ""


@dataclass(frozen=True)
class ProactiveMessage:
    """A message emitted by a module outside a normal chat turn.

    Transport-agnostic on purpose: message sinks decide how to deliver it
    (web chat, Telegram, a product bus, ...).
    """

    text: str
    kind: str = "assistant"
    channel: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _audit_params(arguments: str | None) -> dict[str, Any]:
    try:
        params = json.loads(arguments) if arguments else {}
    except (TypeError, json.JSONDecodeError):
        return {}
    return params if isinstance(params, dict) else {}


def _audit_error(result: Any, explicit: str = "") -> str:
    if explicit:
        return explicit
    if isinstance(result, dict) and result.get("error"):
        return str(result["error"])
    return ""


# Module-level seam: tests (and embedders) can override the default client
# factory without threading an LLMClient through every Brain() call.
# Resolved at Brain.__init__ time, so monkeypatching
# `lumen.core.brain._llm_client_factory` takes effect for later instances.
_llm_client_factory = build_llm_client

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}

# DSML tags: one or more fullwidth/ASCII pipes, optional spaces, and either
# wrapper name.  Shared by the parser, shape detector and sanitizer
# (lumen/core/brain.py:2748, :2934 and :3187).
_DSML_OPEN = r"<\s*[｜|]+\s*DSML\s*[｜|]+\s*"
_DSML_CLOSE = r"<\s*/\s*[｜|]+\s*DSML\s*[｜|]+\s*"
_DSML_QUOTE = r'\\?"'
_DSML_ENVELOPE_RE = re.compile(
    rf"{_DSML_OPEN}(?P<wrapper>tool_calls|calls)\s*>(?P<payload>.*?)"
    rf"{_DSML_CLOSE}(?P=wrapper)\s*>",
    re.DOTALL,
)
_DSML_INVOKE_RE = re.compile(
    rf'{_DSML_OPEN}invoke\s+name={_DSML_QUOTE}(?P<name>[^"\\]+){_DSML_QUOTE}\s*>'
    rf"(?P<params>.*?){_DSML_CLOSE}invoke\s*>",
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    rf'{_DSML_OPEN}parameter\s+name={_DSML_QUOTE}(?P<name>[^"\\]+){_DSML_QUOTE}'
    rf"[^>]*>(?P<value>.*?){_DSML_CLOSE}parameter\s*>",
    re.DOTALL,
)


def _distillation_enabled(config: dict) -> bool:
    """Whether session distillation runs. Default: on, as it always has.

    Precedence, highest first:
      1. `LUMEN_DISTILL` in the environment
      2. `distill:` in config.yaml
      3. on

    Why an off switch exists: the distiller writes durable facts on its own,
    with importance chosen by the model, from a prompt written for a coding
    assistant ("project details", "auth keys"). An embedder whose domain is
    regulated — health, care, finance — may need memory to hold only what its
    own code put there. There was no way to say so short of patching the file.

    An unrecognised value keeps the default and says so, because failing to
    parse a safety switch must not read as "turned off".
    """
    raw = os.environ.get("LUMEN_DISTILL")
    source = "LUMEN_DISTILL"
    if raw is None or not raw.strip():
        raw = config.get("distill")
        source = "config `distill`"
    if raw is None:
        return True
    if isinstance(raw, bool):
        return raw

    value = str(raw).strip().lower()
    if value in _FALSY:
        return False
    if value in _TRUTHY:
        return True
    logger.warning(
        "%s=%r is not a boolean; session distillation stays enabled", source, raw
    )
    return True


class Brain:
    """Lumen's brain — a context assembler, not a routing engine.

    Combines Consciousness + Personality + Body + Catalog into a prompt,
    lets the LLM decide, and executes tool calls.
    """

    def __init__(
        self,
        consciousness: Consciousness,
        personality: Personality,
        memory: Memory,
        connectors: ConnectorRegistry,
        registry: Registry,
        catalog: Catalog | None = None,
        model: str = "deepseek/deepseek-chat",
        flows: list[dict] | None = None,
        mcp_manager=None,
        marketplace=None,
        capability_awareness: CapabilityAwareness | None = None,
        language: str = "en",
        api_key_env: str | None = None,
        flow_action_handler=None,
        config: dict | None = None,
        model_router: ModelRouter | None = None,
        provider_health: ProviderHealthTracker | None = None,
        workspace_index=None,
        llm_client: LLMClient | None = None,
        surface_renderer=None,
    ):
        self.consciousness = consciousness
        self.personality = personality
        self.memory = memory
        self.connectors = connectors
        self.registry = registry
        self.catalog = catalog or Catalog()
        # ── Model resolution: SINGLE SOURCE OF TRUTH ──
        # The model_router is the canonical source for which model to use.
        # self.model is kept as a convenience alias but ALWAYS derives from
        # model_router.get_model("main") so there is never a mismatch.
        self._model_router_config = ModelRouterConfig.from_config(config)
        self.model_router = model_router or ModelRouter(self._model_router_config)
        # If an explicit model was passed (e.g. CLI override), apply it;
        # otherwise, derive from the router config.
        if model and model != self.model_router.get_model("main"):
            self.model_router.set_default(model)
        self.model = self.model_router.get_model("main")
        self.flows = flows or []
        self.mcp_manager = mcp_manager
        self.marketplace = marketplace
        self.capability_awareness = capability_awareness
        self.language = (language or "en").lower()
        self.api_key_env = api_key_env
        self.flow_action_handler = flow_action_handler
        self.config = config or {}
        # ── LLM client: constructor injection with factory default ──
        # The client abstracts the transport (OpenAI-compatible httpx vs
        # litellm) behind the LLMClient protocol. Default is built from the
        # resolved model so auto-detect routing matches what we will call.
        if llm_client is not None:
            self._llm_client: LLMClient = llm_client
        else:
            llm_factory_cfg = dict(self.config)
            models_cfg = dict(llm_factory_cfg.get("models") or {})
            models_cfg["default"] = self.model
            llm_factory_cfg["models"] = models_cfg
            self._llm_client = _llm_client_factory(llm_factory_cfg)
        self.provider_health = provider_health or ProviderHealthTracker.from_config(config)
        self.tool_policy = ToolPolicy()
        self.tool_policy.load_defaults()
        self.tool_policy.load_config(config)
        self.confirmation_gate = ConfirmationGate()
        # Depth 0 is a user turn. run_agent refuses to spawn once this reaches
        # RunLimits.max_depth, before it builds a child.
        self.delegation_depth = 0
        # Extension jobs (E7). The reminder kind stays reserved.
        self.schedule_handlers = ScheduleHandlerRegistry()
        self._tool_audit_hooks: list[dict[str, Any]] = []
        self._tool_audit_seq = 0
        self._last_detected_language: str = self.language
        self._current_messages: list[dict] | None = None  # For contradiction retry
        # Puente opcional al Surface Service (F4): async (surface, data, id) -> dict.
        # Sin transport conectado, la tool responde surface_unavailable sin mentir.
        self._surface_renderer = surface_renderer
        self._cached_lessons_text: str = ""  # Pre-loaded lessons for prompt injection
        self.workspace_index = workspace_index  # For ACL checks (Phase 3)
        self._last_user_email: str = ""  # Current user for ACL (set per-request)
        # The distiller is built either way. A capability that exists and does
        # not fire is easier to audit than one that is missing.
        self._distiller = SessionDistiller(
            memory=self.memory,
            model=self._resolved_model(),
            llm_client=self._llm_client,
        )
        # Public on purpose: an embedder can flip it without env or config.
        self.distillation_enabled = _distillation_enabled(self.config)
        self._distilled_sessions: set[str] = set()
        # Public extension points for products/modules that act outside a turn.
        self._message_sinks: list[dict[str, Any]] = []
        self._prompt_context_providers: list[dict[str, Any]] = []

    # ── Public module hooks ─────────────────────────────────────────────

    def register_message_sink(
        self,
        fn: Callable[[ProactiveMessage], Any],
        *,
        channel: str | None = None,
        name: str | None = None,
    ) -> Callable[[], None]:
        """Register a transport that can receive proactive messages.

        Returns a token that unregisters the sink. Registering the same
        ``name`` twice replaces the previous sink instead of duplicating
        deliveries.
        """
        item = {"fn": fn, "channel": channel, "name": name}
        if name:
            for existing in self._message_sinks:
                if existing.get("name") == name:
                    existing.update(item)
                    return self._unregister_message_sink(existing)
        self._message_sinks.append(item)
        return self._unregister_message_sink(item)

    def _unregister_message_sink(self, item: dict[str, Any]) -> Callable[[], None]:
        def _unregister() -> None:
            if item in self._message_sinks:
                self._message_sinks.remove(item)

        return _unregister

    def register_prompt_context_provider(
        self, fn: Callable[[Session], Any], *, name: str | None = None
    ) -> Callable[[], None]:
        """Register a callable that returns extra system-prompt lines.

        The callable receives the current ``Session`` and may return a
        string, a list of strings, or ``None``. Both sync and async
        callables are supported.
        """
        item = {"fn": fn, "name": name}
        if name:
            for existing in self._prompt_context_providers:
                if existing.get("name") == name:
                    existing.update(item)
                    return self._unregister_prompt_context_provider(existing)
        self._prompt_context_providers.append(item)
        return self._unregister_prompt_context_provider(item)

    def _unregister_prompt_context_provider(
        self, item: dict[str, Any]
    ) -> Callable[[], None]:
        def _unregister() -> None:
            if item in self._prompt_context_providers:
                self._prompt_context_providers.remove(item)

        return _unregister

    async def notify(
        self,
        text: str,
        kind: str = "assistant",
        persist: bool = True,
        channel: str | None = None,
        *,
        session: Session | None = None,
    ) -> int:
        """Emit a proactive message to every live sink that matches ``channel``.

        Returns the number of recipients reported by the sinks. A missing
        transport or memory never raises; it just delivers to fewer places.
        """
        text_value = str(text or "").strip()
        if not text_value:
            return 0
        message = ProactiveMessage(
            text=text_value,
            kind=str(kind or "assistant"),
            channel=channel,
        )
        delivered = await self._deliver_proactive_message(message)

        if persist:
            try:
                await self._persist_proactive_message(
                    text_value, message.kind, channel, session
                )
            except Exception:
                logger.exception("proactive message persistence failed")

        return delivered

    async def _deliver_proactive_message(self, message: ProactiveMessage) -> int:
        total = 0
        for item in list(self._message_sinks):
            sink_channel = item.get("channel")
            if (
                message.channel is not None
                and sink_channel is not None
                and str(sink_channel) != message.channel
            ):
                continue
            try:
                result = item["fn"](message)
                if inspect.isawaitable(result):
                    result = await result
            except Exception:
                logger.exception(
                    "message sink %s failed", item.get("name") or item["fn"]
                )
                continue
            if isinstance(result, bool):
                total += int(result)
            elif isinstance(result, int):
                total += result
            else:
                # A sink that ran without reporting a count received it.
                total += 1
        return total

    async def _persist_proactive_message(
        self,
        text: str,
        kind: str,
        channel: str | None,
        session: Session | None,
    ) -> None:
        if self.memory is None:
            return
        role = "system" if str(kind).lower() == "system" else "assistant"
        if session is not None:
            session.add_message(role, text)
            await self.memory.save_conversation_turn(
                self._scoped_session_id(session),
                role,
                text,
                allow_system=role == "system",
            )
            return
        save = getattr(self.memory, "save_proactive_message", None)
        if save is not None:
            await save(content=text, role=role, scope_key="*", channel=channel)

    async def _load_pending_proactive_messages(self, session: Session) -> None:
        if self.memory is None:
            return
        loader = getattr(self.memory, "list_pending_proactive_messages", None)
        marker = getattr(self.memory, "mark_proactive_message_delivered", None)
        if loader is None:
            return
        scoped_session_id = self._scoped_session_id(session)
        try:
            messages = await loader(scoped_session_id)
        except Exception:
            logger.exception("could not load pending proactive messages")
            return
        if not isinstance(messages, (list, tuple)):
            return
        for message in messages:
            content = str(message.get("content") or "")
            if not content:
                continue
            role = str(message.get("role") or "assistant")
            session.add_message(role, content)
            try:
                await self.memory.save_conversation_turn(
                    scoped_session_id,
                    role,
                    content,
                    allow_system=role == "system",
                )
            except Exception:
                pass
            if marker is not None:
                try:
                    await marker(message["id"], scoped_session_id)
                except Exception:
                    pass

    async def record_system_event(
        self,
        text: str,
        scope: str = "session",
        category: str = "system",
        importance: float = 0.5,
        key: str | None = None,
        *,
        session: Session | None = None,
    ) -> dict | None:
        """Store a durable system fact injected into future prompts.

        ``scope`` is ``session``, ``user`` or ``global``. ``key`` makes the
        fact updatable: recording the same key again replaces its text.
        """
        text_value = str(text or "").strip()
        if not text_value or self.memory is None:
            return None
        scope_value = str(scope or "session").strip().lower()
        if scope_value not in {"session", "user", "global"}:
            scope_value = "session"
        save = getattr(self.memory, "save_system_event", None)
        if save is None:
            return None
        try:
            return await save(
                scope=scope_value,
                scope_key=self._system_scope_key(scope_value, session),
                text=text_value,
                category=str(category or "system"),
                importance=float(importance),
                key=key,
            )
        except Exception:
            logger.exception("could not save system event")
            return None

    async def delete_system_event(
        self,
        key: str,
        *,
        scope: str | None = None,
        session: Session | None = None,
    ) -> bool:
        """Delete durable system events by key.

        Without ``scope`` the key is removed across every scope (useful on
        uninstall, when the original scope may not be known anymore).
        """
        if self.memory is None or not key:
            return False
        delete = getattr(self.memory, "delete_system_event", None)
        if delete is None:
            return False
        scope_value = None
        scope_key = None
        if scope is not None:
            scope_value = str(scope).strip().lower()
            if scope_value not in {"session", "user", "global"}:
                scope_value = "session"
            scope_key = self._system_scope_key(scope_value, session)
        try:
            return await delete(key=key, scope=scope_value, scope_key=scope_key)
        except Exception:
            logger.exception("could not delete system event")
            return False

    @staticmethod
    def _workspace_name(session: Session | None) -> str:
        return str(getattr(session, "workspace", "") or "").strip() or "default"

    @classmethod
    def _user_scope_key(cls, session: Session | None) -> str:
        workspace = cls._workspace_name(session)
        team = str(getattr(session, "team", "") or "").strip() or "no-team"
        email = (
            str(getattr(session, "user_email", "") or "").strip().lower() or "anon"
        )
        return f"user:{workspace}:{team}:{email}"

    @classmethod
    def _system_scope_key(cls, scope: str, session: Session | None) -> str:
        if scope == "global":
            return f"global:{cls._workspace_name(session)}"
        if scope == "user":
            return cls._user_scope_key(session)
        if session is None:
            # A module reacting outside a chat turn has no session yet.
            # The event stays visible to the next session that thinks.
            return "*"
        return cls._scoped_session_id(session)

    def _system_scope_keys(self, session: Session) -> list[tuple[str, str]]:
        return [
            ("session", self._scoped_session_id(session)),
            ("session", "*"),
            ("user", self._user_scope_key(session)),
            ("global", f"global:{self._workspace_name(session)}"),
        ]

    async def _load_system_events(self, session: Session) -> list[dict]:
        if self.memory is None:
            return []
        loader = getattr(self.memory, "list_system_events", None)
        if loader is None:
            return []
        try:
            events = await loader(scope_keys=self._system_scope_keys(session))
        except Exception:
            logger.exception("could not load system events")
            return []
        return list(events) if isinstance(events, (list, tuple)) else []

    async def _collect_prompt_context(self, session: Session) -> list[str]:
        lines: list[str] = []
        for provider in list(self._prompt_context_providers):
            try:
                result = provider["fn"](session)
                if inspect.isawaitable(result):
                    result = await result
            except Exception:
                logger.exception(
                    "prompt context provider %s failed",
                    provider.get("name") or provider["fn"],
                )
                continue
            if result is None:
                continue
            if isinstance(result, str):
                lines.append(result)
            else:
                try:
                    lines.extend(str(item) for item in result if item)
                except TypeError:
                    lines.append(str(result))
        return lines

    async def _persist_tool_output(
        self, tool_name: str, result: Any, session_id: str = ""
    ) -> None:
        """Persist tool results as structured outputs when they look like rich data.

        Only persists results that are non-trivial (dicts with content, lists, etc.)
        to avoid cluttering the output store with simple status strings.
        """
        if not self.memory or not result:
            return

        # Skip simple status strings and errors
        if isinstance(result, str) and len(result) < 20:
            return
        if isinstance(result, dict) and result.get("error"):
            return

        from lumen.core.output_types import OutputType, StructuredOutput

        # Detect output type from tool name
        output_type = OutputType.TEXT
        metadata = {"source_tool": tool_name}

        if "plot" in tool_name or "chart" in tool_name or "graph" in tool_name:
            output_type = OutputType.PLOT
        elif "image" in tool_name or "screenshot" in tool_name:
            output_type = OutputType.IMAGE
        elif "web" in tool_name or "html" in tool_name or "render" in tool_name:
            output_type = OutputType.WEB
        elif "doc" in tool_name or "report" in tool_name or "pdf" in tool_name:
            output_type = OutputType.DOCUMENT

        content = json.dumps(result, ensure_ascii=False, default=str) if not isinstance(result, str) else result

        output = StructuredOutput(
            type=output_type,
            content=content[:10_000],  # Truncate very large outputs
            metadata=metadata,
            session_id=session_id,
        )
        try:
            await self.memory.save_output(output)
        except Exception as e:
            logger.debug(f"Failed to persist tool output: {e}")

    async def _check_tool_confirmation(
        self, tool_name: str, action: str, params: dict | None = None
    ) -> ConfirmDecision | None:
        """Check if a tool requires confirmation and ask the user.

        Returns None if no confirmation needed, or the decision if asked.
        """
        # Determine the tool key for policy lookup
        # Try connector.action format first, then standalone tool
        policy = self.tool_policy.get_policy(tool_name, action)
        if not self.tool_policy.requires_confirmation(policy):
            return None

        logger.info(
            "Tool requires confirmation: %s__%s (risk=%s)",
            tool_name, action, policy.risk,
        )

        response = await self.confirmation_gate.ask(
            tool_name=tool_name,
            action=action,
            risk=policy.risk,
            params=params,
            description=policy.description,
        )
        return response.decision

    def register_tool_audit_hook(
        self,
        hook: Callable[[ToolAuditEvent], Awaitable[None]],
        *,
        name: str,
    ) -> Callable[[], None]:
        """Subscribe an auditor to tool executions. Returns an unregister token."""
        if not callable(hook):
            raise TypeError("tool audit hook must be callable")
        self._tool_audit_seq += 1
        item = {"hook": hook, "name": name, "seq": self._tool_audit_seq}
        self._tool_audit_hooks.append(item)

        def _unregister() -> None:
            if item in self._tool_audit_hooks:
                self._tool_audit_hooks.remove(item)

        return _unregister

    async def _emit_tool_audit_event(
        self,
        *,
        tool_name: str,
        action: str,
        params: dict[str, Any],
        result: Any,
        error: str,
        started_at: float,
        session: Session | None,
    ) -> None:
        if not self._tool_audit_hooks:
            return
        event = ToolAuditEvent(
            tool_name=tool_name,
            action=action,
            params=params,
            result=result,
            error=_audit_error(result, error),
            duration_ms=max((time.perf_counter() - started_at) * 1000, 0.001),
            session_id=str(getattr(session, "session_id", "") or ""),
        )
        for item in list(self._tool_audit_hooks):
            try:
                outcome = item["hook"](event)
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception:
                logger.exception(
                    "tool audit hook %r failed; continuing turn", item["name"]
                )

    def _tool_key_to_skill(self, tool_name: str, action: str) -> str:
        if tool_name.startswith("neo__"):
            return "neo"
        if "__" in tool_name:
            return tool_name.split("__", 1)[0]
        if action:
            return tool_name
        return tool_name

    def _is_tool_allowed_for_session(self, *, tool_name: str, action: str, session: Session | None) -> tuple[bool, str]:
        if session is None:
            return True, ""
        role = str(getattr(session, "role", "") or "").strip().lower()
        if role == "admin":
            return True, ""
        allowed = getattr(session, "enabled_skills", None) or []
        if not allowed:
            return True, ""
        if "*" in allowed:
            return True, ""

        skill_key = self._tool_key_to_skill(tool_name, action)
        normalized_allowed = {str(item).strip() for item in allowed if str(item).strip()}
        if skill_key in normalized_allowed:
            return True, ""
        return False, f"skill_not_enabled_for_team:{skill_key}"

    @staticmethod
    def _scoped_session_id(session: Session) -> str:
        role = str(getattr(session, "role", "") or "").strip().lower()
        workspace = str(getattr(session, "workspace", "") or "").strip() or "default"
        team = str(getattr(session, "team") or "").strip() or "no-team"
        email = str(getattr(session, "user_email", "") or "").strip().lower() or "anon"
        raw = session.session_id
        if role == "admin":
            return f"global:{workspace}:{raw}"
        if role == "team_admin":
            return f"team:{workspace}:{team}:{raw}"
        if role:
            return f"user:{workspace}:{team}:{email}:{raw}"
        return raw

    # ── ACL check (Phase 3: Skill ACL via skill_acl.py) ───────────────────

    def _check_skill_acl(self, tool_name: str, user_email: str) -> str | None:
        """Check workspace ACL for a tool before execution.

        Layered approach: skill-based ACL (session.enabled_skills) +
        skill_acl.py module (per-tool mapping). Admins skip ACL.
        Non-workspace mode skips ACL. Unknown mappings fail open.
        """
        from lumen.core.skill_acl import check_skill_access, get_acl_denial_message, extract_skill_from_tool_call

        # Non-workspace mode → skip ACL
        if self.workspace_index is None:
            return None

        # Brain-internal tools are never ACL-gated
        if tool_name.startswith("neo__"):
            return None

        # Extract the skill name this tool maps to
        skill_name = extract_skill_from_tool_call(tool_name, self.registry)
        if skill_name is None:
            # Unmapped → fail open
            return None

        # Check access
        if not check_skill_access(skill_name, user_email, self.workspace_index):
            return get_acl_denial_message()

        return None

    def _resolved_model(self, role: str = "main") -> str:
        """Route model through OpenRouter when OpenRouter creds are active.

        Uses model_router for role-based routing if available.
        """
        model = self.model_router.get_model(role) if self.model_router else (self.model or "")
        if self.api_key_env == "OPENROUTER_API_KEY" and not model.startswith("openrouter/"):
            return f"openrouter/{model}"
        return model

    def _infer_current_provider_name(self, model: str) -> str:
        """Infer provider name from model string for health tracking."""
        if not self.provider_health or not model:
            return "unknown"
        # Check if any registered provider matches this model
        for name, entry in self.provider_health._providers.items():
            if entry.model == model:
                return name
        # Fallback: extract from model prefix
        if "/" in model:
            return model.split("/")[0]
        return "unknown"

    def _guard_capability_claims(self, response: str) -> str:
        """Verify the LLM response doesn't claim capabilities Lumen doesn't have.

        Only corrects when the response AFFIRMS having/using a capability
        that's not installed or ready. Passes through responses that are
        already truthful (acknowledging it's missing) or about installing.
        """
        claimed = self._detect_capability_mentions(response)
        if not claimed:
            return response

        false_claims = []
        for name in claimed:
            cap = self._find_capability(name)
            if cap is not None and cap.is_ready():
                continue
            # Only flag if the response AFFIRMS having/using it
            if self._is_affirmative_claim(response, name):
                false_claims.append(name)

        if not false_claims:
            return response

        correction_parts = []
        for name in false_claims:
            cap = self._find_capability(name)
            if cap is None:
                correction_parts.append(
                    f"No tengo {name} instalado. ¿Querés que lo instale?"
                )
            else:
                correction_parts.append(
                    f"{name} no está listo para usar todavía."
                )

        return " ".join(correction_parts)

    _AFFIRMATIVE_PATTERNS = (
        r"(?:tengo|I have |I can |puedo usar|puedo enviar|está configurado|"
        r"is configured|está listo|is ready|está disponible|is available|"
        r"ya puedo|funciona|works|ready to use|"
        r"^sí,|^yes,|^si,|^claro)"
    )

    _NEGATIVE_PATTERNS = (
        r"(?:no tengo|I don't have|I cannot|no puedo|no está|is not |"
        r"instalar|install|quiero instalar|want to install|"
        r"configurar|setup|falta|missing|need to|necesito)"
    )

    def _is_affirmative_claim(self, response: str, capability_name: str) -> bool:
        """Check if the response AFFIRMS having a capability (vs just mentioning it)."""
        text_lower = response.lower()
        sentences = re.split(r"[.!?]", text_lower)
        for sentence in sentences:
            if capability_name not in sentence:
                continue
            if re.search(self._NEGATIVE_PATTERNS, sentence):
                continue
            if re.search(self._AFFIRMATIVE_PATTERNS, sentence):
                return True
        return False

    # Patterns that indicate the model is denying it has a specific capability
    _DENIAL_PATTERNS = (
        r"(?:no tengo|I don't have|I cannot|no puedo|I cannot use|"
        r"I can't|no está|no está disponible|is not available|"
        r"no dispongo|I don't have access|no tengo acceso|"
        r"no está instalado|is not installed|not available|not ready)"
    )

    # Patterns that indicate the model is claiming it can do something.
    # These are pure affirmative markers without negation handling —
    # negation is handled separately in _is_denial_of_capability.
    _ABILITY_PATTERNS = (
        r"(?:puedo(?!\s+usar)|I can(?!\s+use)|I could|can use|would be able|"
        r"tengo(?!\s+el?|un)|I have|"
        r"está disponible(?!\s+para)|is available|listo|ready to|going to)"
    )

# Negation patterns — if these phrases appear near a capability name,
    # the response is a denial. Use IGNORECASE flag when matching.
    _NEGATION_WORDS = (
        r"(?:no\s+(?:tengo|puedo|esta|tiene|dispongo)|"
        r"i\s+(?:do['']?n['']?t\s+have|dont\s+have|can['']?t(?:\s+(?:use|have|access|run|execute))?|cant(?:\s+(?:use|have|access|run|execute))?|cannot)|"
        r"is\s+not\s+(?:available|installed|ready)|"
        r"no\s+esta\s+(?:disponible|instalado|listo))"
    )

    # Affirmation words — pure affirmative markers near a capability name.
    # These indicate the model is claiming it has the capability.
    _ABILITY_PATTERNS = (
        r"(?:puedo(?!\s+(?:usar|ejecutar|hacer))|"
        r"I\s+can(?!\s+(?:use|execute|do|run|have|access))|"
        r"I\s+could|can\s+use|would\s+be\s+able|"
        r"tengo(?!\s+(?:el?|un|una)\s)|"
        r"I\s+have|"
        r"está\s+disponible(?!\s+para)|"
        r"is\s+available(?!\s+for)|"
        r"listo|ready\s+to|going\s+to)"
    )

    def _detect_capability_denial(self, response: str) -> list[dict]:
        """Detect when the LLM wrongly denies a capability it actually has READY.

        Returns a list of dicts with the capability name and a truth correction.
        Only flags denials of capabilities that are actually READY.
        """
        denied = self._detect_capability_mentions(response)
        if not denied:
            return []

        denials: list[dict] = []
        for name in denied:
            cap = self._find_capability(name)
            # Only flag if the capability IS READY (the contradiction)
            if cap is not None and cap.is_ready():
                if self._is_denial_of_capability(response, name):
                    dn = cap.metadata.get("display_name") or cap.name
                    denials.append({
                        "name": name,
                        "display_name": dn,
                        "capability": cap,
                    })

        return denials

    def _is_denial_of_capability(self, response: str, capability_name: str) -> bool:
        """Check if the response DENIES having a specific capability.

        Uses proximity: if negation phrases ("no tengo", "I don't have")
        appear near the capability name, the response is a denial.
        Pure affirmations ("tengo", "I have") cancel the denial only if
        they appear WITHOUT a nearby negation.
        """
        text_lower = response.lower()
        sentences = re.split(r"[.!?]", text_lower)
        for sentence in sentences:
            if capability_name not in sentence:
                continue
            name_pos = sentence.find(capability_name)
            # Build proximity window around the name (±20 chars)
            start = max(0, name_pos - 20)
            end = name_pos + len(capability_name) + 20
            nearby = sentence[start:end]

            has_negation = bool(re.search(self._NEGATION_WORDS, nearby, re.IGNORECASE))
            has_affirmation = bool(re.search(self._ABILITY_PATTERNS, nearby, re.IGNORECASE))

            # Denial if negation is near, regardless of affirmation.
            # An affirmation only cancels a denial when it appears in a
            # SEPARATE clause without negation (the overall sentence check
            # already handles this by splitting on [.!?]).
            if has_negation:
                return True
        return False

    async def _retry_with_contradiction_evidence(
        self,
        messages: list[dict],
        denials: list[dict],
        original_response: str,
        tools: list[dict] | None,
    ) -> dict:
        """Retry the LLM with direct evidence about READY capabilities.

        If the LLM denied a READY capability, show it the truth and
        ask it to reformulate. One retry only — if it persists, correct directly.
        """
        directive = self._build_contradiction_directive(denials)
        retry_messages = messages[:-1] if messages else []  # Remove the wrong response
        retry_messages.append({
            "role": "user",
            "content": (
                f"{directive}\n\n"
                f"Your previous response contained a contradiction:\n"
                f'"{original_response}"\n\n'
                f"Reformulate your answer acknowledging that you do have "
                f"the capability mentioned above, and complete the user's request."
            ),
        })

        try:
            options = self._completion_options(purpose="contradiction", tools=tools)
            response = await self._acomplete(options=options, messages=retry_messages)
            return self._safe_extract_content(response)
        except Exception:
            return ""

    def _build_contradiction_directive(self, denials: list[dict]) -> str:
        """Build a directive that shows the LLM its actual READY capabilities."""
        lines = [
            "## Contradiction Correction — READ THESE FACTS:",
            "The capability you just denied is actually READY right now. "
            "Here is the exact status from your live Registry:",
        ]
        for item in denials:
            cap = item["capability"]
            dn = item["display_name"]
            provides = cap.provides[:3] if cap.provides else []
            provides_str = ", ".join(provides) if provides else "general capability"
            lines.append(
                f"- **{dn}**: READY (status={cap.status.value}) "
                f"→ provides: {provides_str}"
            )

        lines.append(
            "\nDo NOT repeat the previous wrong answer. "
            "Use this tool now and respond correctly to the user."
        )
        return "\n".join(lines)
        """Check if the response AFFIRMS having a capability (vs just mentioning it)."""
        import re
        text_lower = response.lower()
        # Find sentences containing the capability name
        sentences = re.split(r'[.!?]', text_lower)
        for sentence in sentences:
            if capability_name not in sentence:
                continue
            # If the sentence already denies having it, it's truthful
            if re.search(self._NEGATIVE_PATTERNS, sentence):
                continue
            # If the sentence affirms having/using it, it's a false claim
            if re.search(self._AFFIRMATIVE_PATTERNS, sentence):
                return True
        return False

    def _detect_capability_mentions(self, text: str) -> list[str]:
        """Detect capability/channel names mentioned in a response."""
        text_lower = text.lower()
        found = []
        for name in self._known_capability_names():
            if re.search(r'\b' + re.escape(name) + r'\b', text_lower):
                found.append(name)
        return found

    def _known_capability_names(self) -> list[str]:
        """Collect all known capability names from registry and catalog."""
        names = set()
        for cap in self.registry.all():
            names.add(cap.name.lower())
            dn = cap.metadata.get("display_name")
            if dn:
                names.add(dn.lower())
        for mod in self.catalog.modules:
            names.add(mod.get("name", "").lower())
            dn = mod.get("display_name")
            if dn:
                names.add(dn.lower())
        # Remove empty and very short names (would cause false positives)
        return [n for n in names if len(n) >= 3]

    def _find_capability(self, name: str):
        """Find a capability by name or display_name (case-insensitive)."""
        name_lower = name.lower()
        for cap in self.registry.all():
            if cap.name.lower() == name_lower:
                return cap
            dn = cap.metadata.get("display_name")
            if dn and dn.lower() == name_lower:
                return cap
        return None

    def _language_directive(
        self, message: str | None = None, session: Session | None = None,
        *,
        language_override: str | None = None,
    ) -> str:
        if language_override:
            resolved_language = language_override
        else:
            resolved_language = self._resolve_conversation_language(message, session)
        mapping = {
            "es": "Respond in Spanish (español rioplatense, natural y cálido).",
            "en": "Respond in English.",
            "pt": "Respond in Portuguese.",
            "fr": "Respond in French.",
            "it": "Respond in Italian.",
            "de": "Respond in German.",
        }
        directive = mapping.get(
            resolved_language,
            f"Respond in the user's language naturally (code: {resolved_language}).",
        )
        if resolved_language != self.language:
            config_language = mapping.get(
                self.language,
                f"the configured default locale ({self.language})",
            )
            return (
                f"Default locale hint: {config_language} "
                f"But in this conversation, follow the user's actual language. {directive}"
            )
        return directive

    def _resolve_conversation_language(
        self, message: str | None = None, session: Session | None = None
    ) -> str:
        detected = self._detect_obvious_language(message)
        if detected:
            self._last_detected_language = detected
            return detected

        if session:
            recent_user_messages = [
                item.get("content", "")
                for item in reversed(session.history)
                if item.get("role") == "user"
            ]
            for previous_message in recent_user_messages[:3]:
                detected = self._detect_obvious_language(previous_message)
                if detected:
                    self._last_detected_language = detected
                    return detected

        return self.language

    @classmethod
    def _detect_obvious_language(cls, message: str | None) -> str | None:
        text = str(message or "").strip()
        if not text:
            return None

        lowered = text.lower()
        normalized = cls._normalize_message(text)
        tokens = set(re.findall(r"[a-z]+", normalized))
        if not tokens:
            return None

        spanish_markers = {
            "hola",
            "buenas",
            "gracias",
            "quiero",
            "necesito",
            "puedo",
            "puedes",
            "ayuda",
            "ayudame",
            "ayudar",
            "configurar",
            "telegram",
            "como",
            "que",
        }
        english_markers = {
            "hello",
            "hi",
            "thanks",
            "thank",
            "please",
            "want",
            "need",
            "help",
            "configure",
            "setup",
            "what",
            "how",
        }

        spanish_score = len(tokens & spanish_markers)
        english_score = len(tokens & english_markers)

        if any(char in lowered for char in "¿¡ñáéíóú"):
            spanish_score += 1

        if spanish_score > english_score and spanish_score >= 1:
            return "es"
        if english_score > spanish_score and english_score >= 1:
            return "en"
        return None

    @staticmethod
    def _continuity_prefix(session: Session) -> str | None:
        """Session-id prefix that groups all sessions of the same human.

        Mirrors _scoped_session_id without the per-session raw id. Role-less
        sessions (single-user instances) return None: every stored summary
        belongs to the same person.
        """
        role = str(getattr(session, "role", "") or "").strip().lower()
        workspace = str(getattr(session, "workspace", "") or "").strip() or "default"
        team = str(getattr(session, "team", "") or "").strip() or "no-team"
        email = str(getattr(session, "user_email", "") or "").strip().lower() or "anon"
        if role == "admin":
            return f"global:{workspace}:"
        if role == "team_admin":
            return f"team:{workspace}:{team}:"
        if role:
            return f"user:{workspace}:{team}:{email}:"
        return None

    async def _load_session_continuity(self, session: Session) -> dict:
        """Latest session summary + durable facts for this user.

        Distilled knowledge exists in the DB but recall() only surfaces it when
        the current message happens to match — the agent must greet already
        knowing who it is talking to (issue #21).
        """
        empty = {"summary": "", "facts": []}
        if not self.memory:
            return empty
        try:
            prefix = self._continuity_prefix(session)
            summaries = await self.memory.list_session_summaries(
                limit=1, session_prefix=prefix
            )
            facts = await self.memory.list_session_facts(
                limit=10, session_prefix=prefix
            )
        except Exception:
            return empty
        return {
            "summary": summaries[0]["summary"] if summaries else "",
            # Keep the category. It is loaded from the DB one line above and
            # was dropped here, while the `memories` block right below renders
            # it. Hosts that seed facts through `POST /api/memory/facts` use
            # the category to say what a fact IS -- a profile, current state,
            # something a human confirmed -- and none of it reached the model.
            "facts": [{"fact": f["fact"], "category": f.get("category", "")}
                      for f in facts],
        }

    async def _prepare_think_context(
        self,
        message: str,
        session: Session,
        *,
        internal_instruction: str | None = None,
        ephemeral_history: list[dict] | None = None,
        append_user_message: bool = True,
    ):
        """Prepare context, messages, and tools for the LLM call.

        `internal_instruction` is runtime-only context for this turn (a flow
        continuation, for example). It goes into the system prompt and is
        never treated as a user turn. `ephemeral_history` adds messages to the
        prompt without touching `session.history`, and `append_user_message`
        can be disabled when there is no new user message for this call.

        Returns (context, messages, tools) tuple.
        """
        # 1. Recall relevant memories + cross-session continuity
        memories = await self.memory.recall(message, limit=5)
        continuity = await self._load_session_continuity(session)
        await self._load_pending_proactive_messages(session)
        system_events = await self._load_system_events(session)
        prompt_context = await self._collect_prompt_context(session)

        # 2. Build context — Consciousness + Personality + Body + Catalog + State
        context = {
            "consciousness": self.consciousness.as_context(),
            "personality": self.personality.as_context(slot_values=session.slots),
            "body": self.registry.as_context(),
            "catalog": self.catalog.as_context(
                installed_names={
                    c.name for c in self.registry.list_by_kind(CapabilityKind.MODULE)
                },
                registry=self.registry,
                connectors=self.connectors,
            ),
            "active_flow": session.active_flow,
            "filled_slots": session.slots,
            "pending_slots": session.get_pending_slots(),
            "memories": memories,
            "continuity": continuity,
            "system_events": system_events,
            "prompt_context": prompt_context,
            "available_flows": self.flows,
            "internal_instruction": internal_instruction,
        }

        # 3. Build tools
        tools = self.connectors.as_tools() or []

        # Tool de superficies: enum armado desde el Registry en cada turno.
        # No se cachea: una superficie instalada o confirmada aparece en el
        # turno siguiente sin reiniciar.
        surface_tool = build_render_surface_tool(self.registry)
        if surface_tool is not None:
            tools.append(surface_tool)

        # Add read_skill tool — progressive disclosure (from OpenClaw pattern)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "neo__read_skill",
                    "description": (
                        "Read the full instructions of one of my installed skills. "
                        "Use this when you need detailed guidance on how to perform "
                        "a specific task that matches a skill."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "skill_name": {
                                "type": "string",
                                "description": "Name of the skill to read",
                            }
                        },
                        "required": ["skill_name"],
                    },
                },
            }
        )

        # Add module search tool — Lumen recommends modules for gaps
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "neo__search_modules",
                    "description": (
                        "Search the module catalog for modules that can add "
                        "a capability I don't have yet. Use this when the user "
                        "asks for something I cannot do — find a module that "
                        "fills the gap and recommend installing it."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "What capability is needed",
                            }
                        },
                        "required": ["query"],
                    },
                },
            }
        )

        # Add module setup save tool — persists collected env values
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "neo__save_module_setup",
                    "description": (
                        "Save configuration values for a module that needs setup. "
                        "Call this ONLY when the user has explicitly provided concrete "
                        "values (tokens, IDs, keys) during a setup conversation. "
                        "Do NOT call this with conversational text or acknowledgments. "
                        "Values are validated and normalized automatically."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "module_name": {
                                "type": "string",
                                "description": "The module name (e.g. 'x-lumen-comunicacion-telegram')",
                            },
                            "values": {
                                "type": "object",
                                "description": "Map of env var names to their values (e.g. {\"TELEGRAM_BOT_TOKEN\": \"123:ABC\"})",
                            },
                        },
                        "required": ["module_name", "values"],
                    },
                },
            }
        )

        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "neo__save_artifact_setup",
                    "description": (
                        "Save configuration values for any pending artifact setup flow "
                        "(for example MCP servers or native modules)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "kind": {
                                "type": "string",
                                "description": "Artifact kind (native, mcp, manual, external)",
                            },
                            "artifact_id": {
                                "type": "string",
                                "description": "Artifact identifier (module/server id)",
                            },
                            "values": {
                                "type": "object",
                                "description": "Map of setup variable names to their values",
                            },
                        },
                        "required": ["kind", "artifact_id", "values"],
                    },
                },
            }
        )

        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "neo__check_capability",
                    "description": (
                        "Check whether I actually have a specific capability right now. "
                        "Searches my Registry for matching skills, connectors, modules, "
                        "channels, and MCP servers — across all statuses. "
                        "If nothing matches in the Registry, also checks the Catalog "
                        "for installable options. "
                        "Call this BEFORE claiming you can or cannot do something, "
                        "especially when a user asks about a specific capability by name."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": (
                                    "What capability to look for. "
                                    "Can be a name (e.g. 'telegram', 'web-search'), "
                                    "a description (e.g. 'send messages'), "
                                    "or a concept (e.g. 'email', 'calendar')."
                                ),
                            }
                        },
                        "required": ["query"],
                    },
                },
            }
        )

        # 4. Build prompt (tools must be built first for Phase 2.4)
        messages = self._build_prompt(
            context,
            message,
            session,
            tools,
            ephemeral_history=ephemeral_history,
            append_user_message=append_user_message,
        )

        # Store messages for contradiction retry (Phase 2.3)
        self._current_messages = messages[:]

        tools = tools if tools else None

        return context, messages, tools

    async def think(self, message: str, session: Session) -> dict:
        """Receive message -> assemble context -> LLM decides -> response."""

        offer_result = await self._maybe_handle_pending_setup_offer(message, session)
        if offer_result is not None:
            return await self._finalize_turn(session, message, offer_result)

        flow_result = await self._maybe_handle_runtime_flow(message, session)
        if flow_result is not None:
            return await self._finish_flow_turn(session, message, flow_result)

        # 2. Check for flow triggers if no active flow
        if not session.active_flow:
            triggered = self._match_flow_trigger(message)
            if triggered:
                session.start_flow(triggered)
                flow_result = await self._maybe_handle_runtime_flow(message, session)
                if flow_result is not None:
                    return await self._finish_flow_turn(session, message, flow_result)

            # 2b. Natural-language setup: if the user mentions a module that
            # has pending setup (by alias), start the flow directly. This
            # prevents the LLM from trying to handle setup conversationally
            # and failing to persist values.
            setup_match = self._match_natural_setup(message)
            if setup_match is not None:
                session.start_flow(setup_match)
                flow_result = await self._maybe_handle_runtime_flow(message, session)
                if flow_result is not None:
                    return await self._finish_flow_turn(session, message, flow_result)

            # 2c. User explicitly requests setup ("configurémolo", "setup")
            # and there's exactly one pending flow — start it without making
            # the user name the module.
            if self._message_requests_setup(message):
                setup_flows = [
                    f for f in self.flows if self._supports_runtime_flow(f)
                ]
                if len(setup_flows) == 1:
                    session.start_flow(setup_flows[0])
                    flow_result = await self._maybe_handle_runtime_flow(
                        message, session
                    )
                    if flow_result is not None:
                        return await self._finish_flow_turn(session, message, flow_result)
                elif len(setup_flows) > 1:
                    # Multiple flows — ask which one, don't guess
                    artifacts = []
                    for flow in setup_flows:
                        aid = self._flow_artifact_id(flow)
                        if aid:
                            artifacts.append({
                                "id": aid,
                                "display_name": str(
                                    flow.get("display_name") or aid
                                ),
                                "kind": str(flow.get("kind") or "native"),
                            })
                    return await self._finalize_turn(
                        session,
                        message,
                        {
                            "message": self._render_setup_offer_clarification(
                                artifacts
                            ),
                        },
                    )

        result = await self._think_core(message, session)
        return await self._finalize_turn(session, message, result)

    async def _think_core(
        self,
        message: str,
        session: Session,
        *,
        internal_instruction: str | None = None,
        ephemeral_history: list[dict] | None = None,
        append_user_message: bool = True,
    ) -> dict:
        """context → LLM → tool loop, WITHOUT `_finalize_turn`.

        The caller decides how the turn is finalized. `_finish_flow_turn` needs
        the core on its own so it can run the flow part and the continuation
        before persisting one combined assistant reply.

        `internal_instruction`/`ephemeral_history` let a flow continuation run
        with runtime-only context instead of a synthetic user turn.
        """
        context, messages, tools = await self._prepare_think_context(
            message,
            session,
            internal_instruction=internal_instruction,
            ephemeral_history=ephemeral_history,
            append_user_message=append_user_message,
        )

        try:
            options = self._completion_options(purpose="main", tools=tools)
            start_time = time.monotonic()
            response = await self._acomplete(options=options, messages=messages)
            elapsed = time.monotonic() - start_time
            # Record provider health if available
            if self.provider_health:
                provider_name = self._infer_current_provider_name(options["model"])
                self.provider_health.record_success(provider_name, latency=elapsed)
        except Exception as e:
            logger.exception(
                "llm_completion_failed phase=main model=%s provider=%s session=%s",
                options.get("model") if "options" in locals() else None,
                self._infer_current_provider_name(options.get("model")) if "options" in locals() else None,
                getattr(session, "id", None),
            )
            # Record failure if provider health is tracking
            if self.provider_health:
                provider_name = self._infer_current_provider_name(
                    self._resolved_model() if hasattr(self, '_resolved_model') else ""
                )
                self.provider_health.record_failure(provider_name, error=str(e))
            return {"message": f"I had trouble thinking: {e}", "tool_calls": []}

        # 6. Tool use loop — if LLM called tools, execute and send results back
        return await self._tool_use_loop(
            response, messages, tools, session=session, max_iterations=self._max_tool_iterations()
        )

    async def _finish_flow_turn(
        self, session: Session, message: str, flow_result: dict
    ) -> dict:
        """Close a flow turn, optionally chaining a follow-up think in the same turn.

        A flow may declare `continue: true` (plus an optional
        `continue_message` template). When it does, the flow is finalized as
        usual and then a normal `think` runs with the slots already snapshotted
        before `complete_flow()` cleared them. Without the option this is
        exactly the old `_finalize_turn` behaviour.

        The continuation instruction is internal: it reaches the LLM as prompt
        context, never as a user turn, and the flow text plus the follow-up are
        persisted as a single assistant reply to the real user message.
        """
        cont = flow_result.pop("_continue", None)
        if not cont:
            return await self._finalize_turn(session, message, flow_result)

        # Guard/annotate the flow text without writing it to memory yet: the
        # real user message and the combined assistant reply are persisted once
        # at the end.
        flow_result = await self._finalize_turn(
            session, message, flow_result, persist=False
        )
        flow_text = flow_result.get("message", "")
        user_history = flow_result.get("user_message_for_history", message)
        ephemeral = [{"role": "user", "content": user_history}]
        if flow_text:
            ephemeral.append({"role": "assistant", "content": flow_text})

        follow = await self._think_core(
            user_history,
            session,
            internal_instruction=cont["prompt"],
            ephemeral_history=ephemeral,
            append_user_message=False,
        )
        combined = {
            "message": "\n\n".join(
                t for t in (flow_text, follow.get("message", "")) if t
            ),
            "tool_calls": follow.get("tool_calls", []),
            "action_result": flow_result.get("action_result"),
            "user_message_for_history": user_history,
            "continued": True,
        }
        return await self._finalize_turn(session, message, combined)

    def _build_synthetic_response(
        self, content: str, buffered_tool_calls: list[dict], finish_reason: str | None = None
    ):
        """Build a synthetic response object from streamed tool call fragments."""
        from types import SimpleNamespace

        tool_calls = []
        for tc in buffered_tool_calls:
            if tc["function"]["name"]:
                func = SimpleNamespace(
                    name=tc["function"]["name"],
                    arguments=tc["function"]["arguments"],
                )
                tool_calls.append(
                    SimpleNamespace(
                        id=tc["id"] or f"stream-{uuid.uuid4()}",
                        type="function",
                        function=func,
                    )
                )

        msg = SimpleNamespace(
            content=content,
            tool_calls=tool_calls if tool_calls else None,
            model_dump=lambda: {
                "role": "assistant",
                "content": content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ]
                if tool_calls
                else None,
            },
        )

        choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
        return SimpleNamespace(choices=[choice])

    @staticmethod
    def _to_legacy_response(llm_response: LLMResponse):
        """Adapt a normalized LLMResponse to the legacy `.choices[0].message`
        shape the tool-use loop and `_safe_extract_content` consume.

        Keeps the (battle-tested) downstream logic byte-for-byte identical
        while the transport is swapped from `litellm.acompletion` to the
        injected `LLMClient`. Mirrors `_build_synthetic_response`'s shape.
        """
        tool_calls = None
        if llm_response.tool_calls:
            tool_calls = []
            for call in llm_response.tool_calls:
                arguments = call.get("arguments")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments) if arguments is not None else ""
                tool_calls.append(
                    SimpleNamespace(
                        id=call.get("id") or f"llm-{uuid.uuid4()}",
                        type="function",
                        function=SimpleNamespace(
                            name=call.get("name"), arguments=arguments
                        ),
                    )
                )

        content = llm_response.content or ""
        msg = SimpleNamespace(
            content=content,
            tool_calls=tool_calls,
            model_dump=lambda: {
                "role": llm_response.role or "assistant",
                "content": content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ]
                if tool_calls
                else None,
            },
        )
        choice = SimpleNamespace(
            message=msg, finish_reason=llm_response.finish_reason
        )
        return SimpleNamespace(choices=[choice])

    async def _acomplete(self, *, options: dict[str, Any], messages: list[dict]):
        """Run a non-streaming completion through the injected LLMClient and
        return it in the legacy `.choices[0].message` response shape."""
        llm_response = await self._llm_client.complete(
            model=options["model"],
            messages=messages,
            tools=options.get("tools"),
            temperature=options["temperature"],
            max_tokens=options["max_tokens"],
        )
        return self._to_legacy_response(llm_response)

    async def _short_circuit_events(self, session: Session, message: str, result: dict):
        """Emit a turn that answered without reaching the LLM.

        Its text as a delta, then the same text as `final`, so every path out
        of `think_stream` ends the same way and a caller can always rely on
        `final` arriving.
        """
        result = await self._finalize_turn(session, message, result)
        text = result.get("message", "")
        yield {"type": "delta", "content": text}
        yield {"type": "final", "content": text}

    async def think_stream(self, message: str, session: Session):
        """Stream LLM response as an async generator.

        Event types: `reasoning`, `delta`, `tool_*`, `error`, and `final`.

        `final` carries the turn's complete text — the same string persisted to
        memory. It is not a repeat of the deltas: `_finalize_turn` runs the
        capability guard and the contradiction retry, both of which can rewrite
        the message after the deltas are already out the door. A caller that
        stores the concatenation of deltas can end up holding text Lumen never
        said. Terminal either way: on failure the stream ends with `error` and
        no `final`.
        """

        offer_result = await self._maybe_handle_pending_setup_offer(message, session)
        if offer_result is not None:
            async for event in self._short_circuit_events(session, message, offer_result):
                yield event
            return

        flow_result = await self._maybe_handle_runtime_flow(message, session)
        if flow_result is not None:
            async for event in self._finish_flow_turn_stream(
                session, message, flow_result
            ):
                yield event
            return

        # Check for flow triggers if no active flow
        if not session.active_flow:
            triggered = self._match_flow_trigger(message)
            if triggered:
                session.start_flow(triggered)
                flow_result = await self._maybe_handle_runtime_flow(message, session)
                if flow_result is not None:
                    async for event in self._finish_flow_turn_stream(
                        session, message, flow_result
                    ):
                        yield event
                    return

            setup_match = self._match_natural_setup(message)
            if setup_match is not None:
                session.start_flow(setup_match)
                flow_result = await self._maybe_handle_runtime_flow(message, session)
                if flow_result is not None:
                    async for event in self._finish_flow_turn_stream(
                        session, message, flow_result
                    ):
                        yield event
                    return

            if self._message_requests_setup(message):
                setup_flows = [
                    f for f in self.flows if self._supports_runtime_flow(f)
                ]
                if len(setup_flows) == 1:
                    session.start_flow(setup_flows[0])
                    flow_result = await self._maybe_handle_runtime_flow(
                        message, session
                    )
                    if flow_result is not None:
                        async for event in self._finish_flow_turn_stream(
                            session, message, flow_result
                        ):
                            yield event
                        return
                elif len(setup_flows) > 1:
                    artifacts = []
                    for flow in setup_flows:
                        aid = self._flow_artifact_id(flow)
                        if aid:
                            artifacts.append({
                                "id": aid,
                                "display_name": str(
                                    flow.get("display_name") or aid
                                ),
                                "kind": str(flow.get("kind") or "native"),
                            })
                    async for event in self._short_circuit_events(
                        session,
                        message,
                        {
                            "message": self._render_setup_offer_clarification(
                                artifacts
                            ),
                        },
                    ):
                        yield event
                    return

        async for event in self._think_stream_turn(message, session):
            yield event

    async def _think_stream_turn(
        self,
        message: str,
        session: Session,
        *,
        internal_instruction: str | None = None,
        ephemeral_history: list[dict] | None = None,
        append_user_message: bool = True,
        persist: bool = True,
    ):
        """context → stream → tool loop → `_finalize_turn` → `final`.

        The normal `think_stream` path forwards every event from here. A flow
        continuation (`_finish_flow_turn_stream`) consumes this generator and
        swallows its `final` so it can emit a single combined one.

        `internal_instruction`/`ephemeral_history` carry runtime-only context
        instead of a synthetic user turn. With `persist=False` the turn is not
        written to memory/history; the caller finalizes the combined turn once.
        """
        context, messages, tools = await self._prepare_think_context(
            message,
            session,
            internal_instruction=internal_instruction,
            ephemeral_history=ephemeral_history,
            append_user_message=append_user_message,
        )

        try:
            options = self._completion_options(purpose="main", tools=tools, stream=True)
            chunk_iter = self._llm_client.stream(
                model=options["model"],
                messages=messages,
                tools=options.get("tools"),
                temperature=options["temperature"],
                max_tokens=options["max_tokens"],
            ).__aiter__()
            # Prefetch the first chunk so request-time failures (connection,
            # auth, rate limit) surface here — mirroring the previous
            # behavior where `await acompletion(..., stream=True)` raised
            # before any chunk was consumed.
            try:
                first_chunk = await chunk_iter.__anext__()
            except StopAsyncIteration:
                first_chunk = None
        except Exception as e:
            yield {"type": "error", "content": f"I had trouble thinking: {e}"}
            return

        async def _chained_chunks():
            if first_chunk is not None:
                yield first_chunk
            async for c in chunk_iter:
                yield c

        # Stream processing
        full_content = ""
        buffered_tool_calls = []
        has_tool_calls = False
        content_buffer = ""  # Buffer content when tool_calls are detected
        stream_finish_reason = None

        async for chunk in _chained_chunks():
            finish_reason = chunk.finish_reason
            if finish_reason and (
                finish_reason == "length" or not stream_finish_reason
            ):
                stream_finish_reason = finish_reason

            # Emit reasoning/thinking tokens (DeepSeek R1, Claude extended thinking, etc.)
            rc = chunk.delta_reasoning_content
            if rc:
                yield {"type": "reasoning", "content": rc}

            if chunk.delta_content:
                full_content += chunk.delta_content
                if has_tool_calls:
                    # Suppress pre-tool content — model sent text alongside tool_calls
                    content_buffer += chunk.delta_content
                else:
                    yield {"type": "delta", "content": chunk.delta_content}

            if chunk.delta_tool_calls:
                has_tool_calls = True
                for pos, tc in enumerate(chunk.delta_tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    # Fragments carry either the raw OpenAI shape
                    # ({"index", "id", "function": {"name", "arguments"}}) or
                    # the normalized shape ({"name", "arguments", "id"?,
                    # "index"?}) depending on the client implementation.
                    idx = tc.get("index")
                    if idx is None:
                        idx = pos
                    while len(buffered_tool_calls) <= idx:
                        buffered_tool_calls.append(
                            {"id": "", "function": {"name": "", "arguments": ""}}
                        )
                    if tc.get("id"):
                        buffered_tool_calls[idx]["id"] = tc["id"]
                    func = tc.get("function") if isinstance(tc.get("function"), dict) else None
                    name = (func or tc).get("name")
                    arguments = (func or tc).get("arguments")
                    if name:
                        buffered_tool_calls[idx]["function"]["name"] = name
                    if arguments:
                        if not isinstance(arguments, str):
                            arguments = json.dumps(arguments)
                        buffered_tool_calls[idx]["function"]["arguments"] += arguments

            if finish_reason == "tool_calls":
                has_tool_calls = True

        if has_tool_calls and buffered_tool_calls:
            # Build synthetic response and run tool use loop (streaming version)
            synthetic_response = self._build_synthetic_response(
                full_content, buffered_tool_calls, finish_reason=stream_finish_reason
            )
            result = None
            async for event in self._tool_use_loop_streaming(
                synthetic_response, messages, tools,
                session=session,
                max_iterations=self._max_tool_iterations(),
            ):
                if event.get("type") == "delta":
                    yield event  # Final response text
                    result = event.get("_result")
                elif event.get("type") == "tool_progress":
                    yield event  # "About to run tool X..."
                elif event.get("type") == "tool_result":
                    yield event  # "Tool X completed: ..."
                elif event.get("type") == "tool_status":
                    yield event  # "Iteration 2/3..."

            # Fallback: if streaming didn't produce a result, run the blocking version
            if result is None:
                result = await self._tool_use_loop(
                    synthetic_response, messages, tools,
                    session=session,
                    max_iterations=self._max_tool_iterations(),
                )
                if result.get("message"):
                    yield {"type": "delta", "content": result["message"]}
        else:
            result = {"message": full_content, "tool_calls": []}

        # Finalize turn. Its return value is the text that goes to memory —
        # the capability guard and the contradiction retry may have rewritten
        # it — so it is what the caller has to be told, not what we streamed.
        if persist:
            result = await self._finalize_turn(session, message, result)
        yield {"type": "final", "content": result.get("message", "")}

    async def _finish_flow_turn_stream(
        self, session: Session, message: str, flow_result: dict
    ):
        """Streaming counterpart of `_finish_flow_turn`.

        Emits exactly one `final`. With `continue`, the flow text goes out as
        deltas first and the follow-up's own `final` is folded into a single
        combined one — two finals would make the dashboard overwrite the text
        (`channels/web.py`).

        The continuation instruction is internal: it is prompt-only, never a
        streamed delta, and the whole turn is persisted once as the real user
        message plus the combined assistant reply.
        """
        cont = flow_result.pop("_continue", None)
        if not cont:
            async for event in self._short_circuit_events(
                session, message, flow_result
            ):
                yield event
            return
        flow_result = await self._finalize_turn(
            session, message, flow_result, persist=False
        )
        flow_text = flow_result.get("message", "")
        user_history = flow_result.get("user_message_for_history", message)
        if flow_text:
            yield {"type": "delta", "content": flow_text}
        parts = [flow_text] if flow_text else []
        ephemeral = [{"role": "user", "content": user_history}]
        if flow_text:
            ephemeral.append({"role": "assistant", "content": flow_text})
        async for event in self._think_stream_turn(
            user_history,
            session,
            internal_instruction=cont["prompt"],
            ephemeral_history=ephemeral,
            append_user_message=False,
            persist=False,
        ):
            if event.get("type") == "final":
                if event.get("content"):
                    parts.append(event["content"])
                continue
            yield event
        combined = {
            "message": "\n\n".join(parts),
            "tool_calls": [],
            "action_result": flow_result.get("action_result"),
            "user_message_for_history": user_history,
            "continued": True,
        }
        result = await self._finalize_turn(session, message, combined)
        yield {"type": "final", "content": result.get("message", "")}

    async def think_proactive(
        self,
        *,
        details: dict | None = None,
        announce_text: str | None = None,
        deliver: bool = False,
        channel: str | None = None,
        persist: bool = False,
        session: Session | None = None,
    ) -> str | None:
        """Generate (or relay) a proactive announcement.

        Called by the heartbeat when awareness has pending changes. When a
        product already knows the exact text it can pass ``announce_text``
        (and optional authoritative ``details``) instead of letting the LLM
        invent names or states. ``deliver=True`` routes the result through
        ``notify()`` so it reaches the same live channels as module messages.
        """
        announcement = str(announce_text or "").strip() or None

        if announcement is None:
            awareness_text = None
            if (
                self.capability_awareness
                and self.capability_awareness.has_pending_proactive()
            ):
                awareness_text = self.capability_awareness.format_for_proactive()
            if not awareness_text and not details:
                return None

            if details:
                details_text = json.dumps(details, ensure_ascii=False, default=str)
                prefix = f"{awareness_text}\n\n" if awareness_text else ""
                awareness_text = (
                    f"{prefix}## Authoritative event details\n{details_text}"
                )

            messages = [
                {
                    "role": "system",
                    "content": (
                        f"{self.consciousness.as_context()}\n\n"
                        f"{self._language_directive(language_override=self._last_detected_language)}\n\n"
                        f"{awareness_text}\n\n"
                        "You just noticed something changed in your capabilities. "
                        "Briefly and naturally tell the user about it. "
                        "One or two sentences max. Use your own words. "
                        "If the change seems minor or irrelevant, respond with "
                        "an empty string — don't force an announcement."
                    ),
                }
            ]

            try:
                options = self._completion_options(purpose="proactive")
                response = await self._acomplete(options=options, messages=messages)
                content = self._safe_extract_content(response)
                announcement = content.strip() if content.strip() else None
            except Exception:
                announcement = None

        if announcement and deliver:
            await self.notify(
                announcement,
                kind="assistant",
                persist=persist,
                channel=channel,
                session=session,
            )
        return announcement

    def _read_skill(self, arguments: str) -> dict:
        """Read full SKILL.md content for on-demand loading (progressive disclosure).

        The Body lists skill names and descriptions. This loads the full
        markdown instructions when the LLM decides it needs them.
        """
        params = json.loads(arguments) if arguments else {}
        skill_name = params.get("skill_name", "")

        cap = self.registry.get(CapabilityKind.SKILL, skill_name)
        if not cap:
            for candidate in self.registry.list_by_kind(CapabilityKind.SKILL):
                aliases = (candidate.metadata or {}).get("aliases", [])
                if skill_name in aliases:
                    cap = candidate
                    break
        if not cap:
            return {"error": f"Skill '{skill_name}' not found"}

        skill_path = cap.metadata.get("path")
        if not skill_path:
            return {"error": f"Skill '{skill_name}' has no file path"}

        try:
            content = Path(skill_path).read_text(encoding="utf-8")
            content = self._interpolate_skill_content(content, cap)
            return {"skill": skill_name, "content": content}
        except Exception as e:
            return {"error": f"Cannot read skill '{skill_name}': {e}"}

    def _interpolate_skill_content(self, content: str, cap) -> str:
        """Replace {KEY} placeholders with safe public module config only."""
        metadata = getattr(cap, "metadata", {}) or {}
        module_name = metadata.get("module_name")

        values: dict[str, str] = {}
        cfg = self.config or {}
        if isinstance(cfg, dict):
            for key, value in cfg.items():
                if isinstance(value, (str, int, float, bool)):
                    values[str(key)] = str(value)

            if module_name:
                module_cfg = (cfg.get("secrets") or {}).get(module_name) or {}
                if isinstance(module_cfg, dict):
                    public_values = module_cfg.get("public")
                    if isinstance(public_values, dict):
                        for key, value in public_values.items():
                            if isinstance(value, (str, int, float, bool)):
                                values[str(key)] = str(value)
                    else:
                        # Legacy flat module config: interpolate only clearly non-sensitive keys.
                        for key, value in module_cfg.items():
                            if self._is_safe_public_skill_value(key, value):
                                values[str(key)] = str(value)

        def replace(match):
            key = match.group(1)
            return values.get(key, match.group(0))

        return re.sub(r"\{([A-Z0-9_]+)\}", replace, content)

    def _is_safe_public_skill_value(self, key: str, value) -> bool:
        if not isinstance(value, (str, int, float, bool)):
            return False
        key_upper = str(key).upper()
        sensitive_markers = (
            "_TOKEN",
            "_KEY",
            "_SECRET",
            "PASSWORD",
            "BEARER",
            "CLIENT_SECRET",
        )
        return not any(marker in key_upper for marker in sensitive_markers)

    def _search_modules(self, arguments: str) -> dict:
        """Search the module catalog for modules that fill a capability gap."""
        params = json.loads(arguments) if arguments else {}
        query = params.get("query", "")

        results = self.catalog.find_for_gap(
            query,
            registry=self.registry,
            connectors=self.connectors,
        )
        if not results:
            return {
                "found": 0,
                "message": "No modules found for this capability. "
                "It could be built as a custom module.",
            }

        modules = []
        for mod in results[:3]:
            modules.append(
                {
                    "name": mod["name"],
                    "display_name": mod.get("display_name", mod["name"]),
                    "description": mod.get("description", ""),
                    "price": mod.get("price", "free"),
                    "use_cases": list(mod.get("use_cases") or []),
                    "compatibility": (mod.get("compatibility") or {}).get("status"),
                    "install_hint": f"Install from the Modules panel in the dashboard, "
                    f"or tell me 'install {mod['name']}' and I'll guide you.",
                }
            )

        return {"found": len(modules), "modules": modules}

    def set_surface_renderer(self, renderer) -> None:
        """Conecta (o desconecta con ``None``) el transporte de render.

        Acepta el mismo tipo que el parámetro ``surface_renderer`` del
        constructor: ``(surface, data, render_id) -> dict`` (sync o async).
        Se puede llamar en cualquier momento del ciclo de vida del Brain,
        después de ``bootstrap_runtime`` incluido, para que un kit enchufe su
        shell sin tocar atributos privados.
        """
        self._surface_renderer = renderer

    async def render_surface_data(self, surface, data, id=None):
        """Push ``data`` to an already open surface by id, without an LLM turn.

        Same renderer the ``render_surface`` tool uses. A repeated ``id``
        updates that surface in place.
        """
        from lumen.core.surfaces import render_surface_data as _push

        return await _push(self, surface, data, id=id)

    async def run_agent(
        self,
        *,
        agent,
        task,
        registry=None,
        tools=None,
        session=None,
        workspace=None,
        limits=None,
        model=None,
        wrap_tool=None,
    ):
        """Run a discovered specialist as one child brain. Keyword-only.

        The child does not see this session's history. Its tools are the
        allowlist (``tools`` or the manifest), not this brain's tools.
        """
        from lumen.core.run_agent import run_agent as _run

        return await _run(
            agent=agent,
            task=task,
            parent=self,
            registry=registry if registry is not None else self.registry,
            tools=tools,
            session=session,
            workspace=workspace,
            limits=limits,
            model=model,
            wrap_tool=wrap_tool,
        )

    async def _render_surface(self, arguments: str) -> dict:
        """Puerta de ejecución de render_surface.

        Valida el estado de la superficie ANTES de emitir un render: si la
        superficie dejó de estar READY, responde con error estructurado y no
        toca la shell. Con un transport conectado (surface_renderer), delega
        el render; sin transport, responde surface_unavailable sin mentir.
        """
        try:
            params = json.loads(arguments) if arguments else {}
        except (TypeError, json.JSONDecodeError):
            params = {}
        if not isinstance(params, dict):
            params = {}

        surface = str(params.get("surface") or "").strip()
        data = params.get("data") if isinstance(params.get("data"), dict) else {}
        render_id = params.get("id") if isinstance(params.get("id"), str) else None

        async def _default_render(surface_name: str, _data: dict, _render_id):
            return {"ok": False, "error": "surface_unavailable", "surface": surface_name}

        renderer = self._surface_renderer or _default_render
        return await execute_render_surface(
            self.registry, surface=surface, data=data, render=renderer, id=render_id
        )

    def _check_capability(self, arguments: str) -> dict:
        """Verify whether a specific capability exists and is ready.

        Searches the Registry for fuzzy matches across name, description,
        provides, tags, and display_name. Returns structured results
        separating READY from not-ready matches. Falls back to Catalog
        search when nothing is found in the Registry.
        """
        params = json.loads(arguments) if arguments else {}
        query = str(params.get("query", "")).strip().lower()
        if not query:
            return {"error": "query is required"}

        matches: list[dict] = []
        for cap in self.registry.all():
            score = self._score_capability_match(query, cap)
            if score > 0:
                matches.append({"score": score, "capability": cap})

        matches.sort(key=lambda m: m["score"], reverse=True)

        if matches:
            ready = []
            not_ready = []
            for entry in matches[:10]:
                cap = entry["capability"]
                display_name = cap.metadata.get("display_name") or cap.name
                item = {
                    "name": cap.name,
                    "display_name": display_name,
                    "kind": cap.kind.value,
                    "status": cap.status.value,
                    "description": cap.description,
                    "provides": cap.provides,
                }
                if cap.is_ready():
                    ready.append(item)
                else:
                    item["blocker"] = self._describe_blocker(cap)
                    not_ready.append(item)

            result: dict = {"found": len(matches), "query": query}
            if ready:
                result["ready"] = ready
            if not_ready:
                result["not_ready"] = not_ready
            return result

        catalog_results = self.catalog.find_for_gap(
            query,
            registry=self.registry,
            connectors=self.connectors,
        )
        if catalog_results:
            installable = []
            for mod in catalog_results[:3]:
                installable.append({
                    "name": mod["name"],
                    "display_name": mod.get("display_name", mod["name"]),
                    "description": mod.get("description", ""),
                })
            return {
                "found": 0,
                "query": query,
                "message": (
                    "No matching capability is installed or registered. "
                    "However, these modules from the catalog could provide it."
                ),
                "installable": installable,
            }

        return {
            "found": 0,
            "query": query,
            "message": (
                "No matching capability found — not installed and not "
                "available in the catalog. This would need to be built "
                "as a custom module."
            ),
        }

    @staticmethod
    def _score_capability_match(query: str, cap) -> int:
        """Score how well a capability matches a query. 0 = no match."""
        score = 0
        display_name = str(cap.metadata.get("display_name") or "").lower()
        tags = [str(t).lower() for t in cap.metadata.get("tags", [])]
        # Normalize separators so "send email" matches "send_email"
        query_norm = query.replace(" ", "_").replace("-", "_")

        if query in cap.name.lower() or query_norm in cap.name.lower():
            score += 10
        if query in display_name:
            score += 8
        for prov in cap.provides:
            prov_lower = prov.lower()
            if query in prov_lower or query_norm in prov_lower or prov_lower in query_norm:
                score += 7
        if query in cap.description.lower():
            score += 5
        for tag in tags:
            if query in tag or query_norm in tag or tag in query_norm:
                score += 3

        return score

    @staticmethod
    def _describe_blocker(cap) -> str:
        """Human-readable blocker reason for a not-ready capability."""
        pending_setup = cap.metadata.get("pending_setup") or {}
        env_specs = pending_setup.get("env_specs") or []
        if env_specs:
            names = ", ".join(
                spec.get("label") or spec.get("name") or "unknown"
                for spec in env_specs
            )
            return f"needs setup: {names}"
        if cap.metadata.get("error"):
            return f"error: {cap.metadata['error']}"
        if cap.status.value == "missing_deps":
            return "missing dependencies"
        if cap.status.value == "no_handler":
            return "missing handler implementation"
        if cap.status.value == "available":
            return "not configured yet"
        return "not ready"

    async def _save_module_setup(self, arguments: str) -> dict:
        """Save collected module setup values through the normalization pipeline."""
        if self.flow_action_handler is None:
            return {"error": "Setup persistence is not available in this mode."}

        params = json.loads(arguments) if arguments else {}
        module_name = str(params.get("module_name") or "").strip()
        values = params.get("values")
        if not module_name:
            return {"error": "module_name is required"}
        if not isinstance(values, dict) or not values:
            return {"error": "values must be a non-empty object with env var names as keys"}

        return await self.flow_action_handler(
            f"save_module_env:{module_name}", values
        )

    async def _save_artifact_setup(self, arguments: str) -> dict:
        """Save collected setup values for any artifact kind."""
        if self.flow_action_handler is None:
            return {"error": "Setup persistence is not available in this mode."}

        params = json.loads(arguments) if arguments else {}
        kind = str(params.get("kind") or "").strip()
        artifact_id = str(params.get("artifact_id") or "").strip()
        values = params.get("values")
        if parse_artifact_action(f"save_artifact_env:{kind}:{artifact_id}") is None:
            return {"error": "kind and artifact_id must describe a valid setup target"}
        if not isinstance(values, dict) or not values:
            return {"error": "values must be a non-empty object with setup keys as names"}

        return await self.flow_action_handler(
            f"save_artifact_env:{kind}:{artifact_id}", values
        )

    def _match_flow_trigger(self, message: str) -> dict | None:
        """Check if a message matches any flow trigger."""
        msg_lower = message.lower()
        for flow in self.flows:
            for trigger in flow.get("triggers", []):
                if trigger.lower() in msg_lower:
                    return flow
        return None

    def _match_natural_setup(self, message: str) -> dict | None:
        """Detect when the user mentions a module with pending setup by name.

        This bridges natural-language mentions ("hablar por telegram",
        "conectarme a github") into the deterministic setup flow, preventing
        the LLM from trying to handle setup conversationally and failing
        to persist values.

        Returns the flow if exactly one module matches, None otherwise.
        """
        matches: list[dict] = []
        for flow in self.flows:
            if not self._supports_runtime_flow(flow):
                continue
            artifact_id = self._flow_artifact_id(flow)
            if not artifact_id:
                continue
            if self._message_mentions_module(message, artifact_id):
                matches.append(flow)
        return matches[0] if len(matches) == 1 else None

    async def _maybe_handle_runtime_flow(
        self, message: str, session: Session
    ) -> dict | None:
        flow = session.active_flow
        if not flow or not self._supports_runtime_flow(flow):
            return None

        pending = session.get_pending_slots()
        if not pending:
            return await self._complete_runtime_flow(session)

        if not session.flow_prompted:
            session.flow_prompted = True
            return {
                "message": self._render_flow_prompt(flow, pending[0]),
                "user_message_for_history": message,
            }

        current_slot = pending[0]
        value = str(message or "").strip()
        if not value:
            ask = str(current_slot.get("ask") or "").strip() or "Necesito ese dato."
            return {
                "message": ask,
                "user_message_for_history": "",
            }
        session.fill_slot(current_slot["name"], value)

        remaining = session.get_pending_slots()
        if remaining:
            return {
                "message": self._render_next_slot_message(current_slot, remaining[0]),
                "user_message_for_history": self._flow_history_value(
                    current_slot, value
                ),
            }

        completed = await self._complete_runtime_flow(session)
        completed["user_message_for_history"] = self._flow_history_value(
            current_slot, value
        )
        return completed

    async def _complete_runtime_flow(self, session: Session) -> dict:
        flow = session.active_flow or {}
        slots = dict(session.slots)
        action = str(flow.get("on_complete") or "").strip()
        wants_continue = bool(flow.get("continue"))
        continue_tpl = str(flow.get("continue_message") or "").strip()
        session.complete_flow()

        if not action or self.flow_action_handler is None:
            result: dict = {"message": "Listo."}
        else:
            outcome = await self.flow_action_handler(action, slots, session=session)
            if isinstance(outcome, dict) and str(outcome.get("message") or "").strip():
                result = {
                    "message": str(outcome["message"]).strip(),
                    "action_result": outcome,
                }
            else:
                result = {"message": "Listo.", "action_result": outcome}
        if wants_continue:
            result["_continue"] = {
                "prompt": self._render_continue_prompt(continue_tpl, slots)
            }
        return result

    @staticmethod
    def _render_continue_prompt(template: str, slots: dict) -> str:
        if template:
            return string.Template(template).safe_substitute(slots)
        return (
            "The flow just completed. Without asking anything else, act on it now "
            f"using these filled slots: {json.dumps(slots, ensure_ascii=False)}"
        )

    async def _maybe_handle_pending_setup_offer(
        self, message: str, session: Session
    ) -> dict | None:
        if session.active_flow:
            return None

        offer = session.pending_setup_offer or {}
        artifacts = self._offer_artifacts(offer)
        artifacts = [
            a for a in artifacts
            if self._find_setup_flow(a["id"]) is not None
        ]
        if not artifacts:
            session.pending_setup_offer = None
            return None

        module_ids = [a["id"] for a in artifacts]

        if self._match_flow_trigger(message):
            return None

        explicit_setup_request = self._message_requests_setup(message)
        selected = self._match_setup_offer_module(message, module_ids)
        if selected:
            return await self._start_pending_setup_flow(selected, session)

        if explicit_setup_request:
            if len(artifacts) == 1:
                return await self._start_pending_setup_flow(module_ids[0], session)
            session.pending_setup_offer = {"artifacts": artifacts, "turns_remaining": 1}
            return {
                "message": self._render_setup_offer_clarification(artifacts),
                "preserve_pending_setup_offer": True,
            }

        allow_affirmative_reply = int(offer.get("turns_remaining") or 0) > 0
        if len(artifacts) == 1 and allow_affirmative_reply and self._is_affirmative_reply(message):
            return await self._start_pending_setup_flow(module_ids[0], session)

        if len(artifacts) > 1 and allow_affirmative_reply and self._is_affirmative_reply(message):
            session.pending_setup_offer = {"artifacts": artifacts, "turns_remaining": 1}
            return {
                "message": self._render_setup_offer_clarification(artifacts),
                "preserve_pending_setup_offer": True,
            }

        return None

    async def _start_pending_setup_flow(
        self, module_name: str, session: Session, *, trigger_message: str | None = None
    ) -> dict:
        flow = self._find_setup_flow(module_name)
        if flow is None:
            session.pending_setup_offer = None
            return {"message": "No encontré esa configuración pendiente."}
        session.start_flow(flow)
        # If the user already provided a value (trigger_message), skip the
        # initial prompt and capture it as the first slot value directly.
        if trigger_message:
            session.flow_prompted = True
            return await self._maybe_handle_runtime_flow(
                trigger_message, session
            ) or {"message": "Listo."}
        return await self._maybe_handle_runtime_flow(module_name, session) or {
            "message": "Listo."
        }

    async def _finalize_turn(
        self, session: Session, message: str, result: dict, *, persist: bool = True
    ) -> dict:
        original_message = result["message"]
        result["message"] = self._guard_capability_claims(result["message"])
        self._update_pending_setup_offer(session, result)

        # Phase 2.3: Contradiction retry — when LLM denies a READY capability
        if self._current_messages is not None:
            denials = self._detect_capability_denial(original_message)
            if denials:
                tools = self.connectors.as_tools() or []
                tools = tools if tools else None
                corrected = await self._retry_with_contradiction_evidence(
                    self._current_messages,
                    denials,
                    original_message,
                    tools,
                )
                if corrected:
                    result["message"] = self._guard_capability_claims(corrected)
                else:
                    # Fallback: direct correction if retry also failed
                    corrections = []
                    for item in denials:
                        dn = item["display_name"]
                        corrections.append(
                            f"{dn} is actually READY and available right now."
                        )
                    result["message"] = (
                        f"{' '.join(corrections)} "
                        f"{self._guard_capability_claims(original_message)}"
                    )
            self._current_messages = None

        if not persist:
            return result

        user_history = result.get("user_message_for_history", message)

        session.add_message("user", user_history)
        session.add_message("assistant", result["message"])

        scoped_session_id = self._scoped_session_id(session)
        try:
            await self.memory.save_conversation_turn(
                scoped_session_id, "user", user_history
            )
            if result["message"]:
                await self.memory.save_conversation_turn(
                    scoped_session_id, "assistant", result["message"]
                )
        except Exception:
            pass

        # Phase 2.4: Session distillation — extract durable facts after enough turns
        if (
            self.distillation_enabled
            and len(session.history) >= 4
            and scoped_session_id not in self._distilled_sessions
        ):
            self._distilled_sessions.add(scoped_session_id)
            asyncio.create_task(
                self._distiller.distill_session(scoped_session_id)
            )

        return result

    @staticmethod
    def _supports_runtime_flow(flow: dict) -> bool:
        return parse_artifact_action(str(flow.get("on_complete") or "")) is not None

    def _find_setup_flow(self, artifact_id: str) -> dict | None:
        for flow in self.flows:
            if not self._supports_runtime_flow(flow):
                continue
            if self._flow_artifact_id(flow) == artifact_id:
                return flow
        return None

    def _update_pending_setup_offer(self, session: Session, result: dict) -> None:
        if session.active_flow:
            session.pending_setup_offer = None
            return

        setup_flows = [flow for flow in self.flows if self._supports_runtime_flow(flow)]
        if not setup_flows:
            session.pending_setup_offer = None
            return

        message = str(result.get("message") or "").strip()
        if not self._looks_like_setup_offer(message):
            if not result.get("preserve_pending_setup_offer"):
                session.pending_setup_offer = None
            return

        artifacts: list[dict[str, str]] = []
        for flow in setup_flows:
            aid = self._flow_artifact_id(flow)
            if not aid:
                continue
            artifacts.append({
                "id": aid,
                "display_name": str(flow.get("display_name") or aid),
                "kind": str(flow.get("kind") or "native"),
            })

        seen: set[str] = set()
        unique: list[dict[str, str]] = []
        for a in artifacts:
            if a["id"] not in seen:
                seen.add(a["id"])
                unique.append(a)

        if not unique:
            session.pending_setup_offer = None
            return

        session.pending_setup_offer = {"artifacts": unique, "turns_remaining": 1}

    @staticmethod
    def _flow_artifact_id(flow: dict) -> str:
        parsed = parse_artifact_action(str(flow.get("on_complete") or "").strip())
        if not parsed:
            return ""
        return parsed[1]

    def _resolve_display_name(self, artifact_id: str) -> str:
        flow = self._find_setup_flow(artifact_id)
        if flow:
            return str(flow.get("display_name") or artifact_id)
        return artifact_id

    @staticmethod
    def _offer_artifacts(offer: dict) -> list[dict[str, str]]:
        """Extract enriched artifacts from a pending_setup_offer.

        Handles both the new enriched format ``{artifacts: [{id, display_name, kind}]}``
        and the legacy ``{modules: ["id1", "id2"]}`` format.
        """
        artifacts = offer.get("artifacts")
        if artifacts and isinstance(artifacts, list):
            return [a for a in artifacts if isinstance(a, dict) and a.get("id")]
        modules = offer.get("modules")
        if modules and isinstance(modules, list):
            return [
                {"id": m, "display_name": str(m), "kind": "native"}
                for m in modules
                if isinstance(m, str) and m
            ]
        return []

    @staticmethod
    def _normalize_message(text: str) -> str:
        normalized = unicodedata.normalize("NFKD", str(text or ""))
        ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
        return re.sub(r"\s+", " ", ascii_text).strip().lower()

    @classmethod
    def _is_greeting_like(cls, message: str) -> bool:
        """Check if a message is a greeting or small talk, not a value response."""
        normalized = cls._normalize_message(message)
        if not normalized:
            return False
        compact = re.sub(r"[^a-z0-9\s]", " ", normalized)
        compact = re.sub(r"\s+", " ", compact).strip()
        greetings = {
            "hola", "buenas", "hello", "hi", "hey", "buen dia", "buenos dias",
            "buenas tardes", "buenas noches", "good morning", "good evening",
            "que tal", "como estas", "how are you", "whats up", "que onda",
            "que haces", "como va", "como andas",
        }
        return compact in greetings

    @classmethod
    def _is_affirmative_reply(cls, message: str) -> bool:
        normalized = cls._normalize_message(message)
        if not normalized:
            return False

        compact = re.sub(r"[^a-z0-9\s]", " ", normalized)
        compact = re.sub(r"\s+", " ", compact).strip()
        affirmatives = {
            "si",
            "dale",
            "yes",
            "ok",
            "okay",
            "oki",
            "va",
            "claro",
            "de una",
            "listo",
        }
        return compact in affirmatives

    @classmethod
    def _looks_like_setup_offer(cls, message: str) -> bool:
        normalized = cls._normalize_message(message)
        if "?" not in message:
            return False
        return any(keyword in normalized for keyword in ("config", "setup", "set up"))

    @classmethod
    def _message_requests_setup(cls, message: str) -> bool:
        normalized = cls._normalize_message(message)
        return any(
            phrase in normalized
            for phrase in (
                "setup",
                "set up",
                "configure",
                "configurar",
                "configura",
                "configuracion",
                "configuracion de",
                "configure it",
                "configuralo",
            )
        )

    @classmethod
    def _match_setup_offer_module(
        cls, message: str, module_names: list[str]
    ) -> str | None:
        normalized = cls._normalize_message(message)
        for module_name in module_names:
            aliases = cls._module_aliases(module_name)
            if any(alias in normalized for alias in aliases):
                return module_name
        return None

    @classmethod
    def _message_mentions_module(cls, message: str, module_name: str) -> bool:
        return cls._match_setup_offer_module(message, [module_name]) == module_name

    @staticmethod
    def _module_aliases(module_name: str) -> set[str]:
        aliases = {str(module_name or "").strip().lower()}
        pieces = [
            piece
            for piece in re.split(r"[-_]", str(module_name or "").lower())
            if len(piece) >= 4 and piece not in {"lumen", "module", "modulo"}
        ]
        aliases.update(pieces)
        if pieces:
            aliases.add(" ".join(pieces))
            aliases.add(pieces[-1])
        return {alias for alias in aliases if alias}

    @staticmethod
    def _render_setup_offer_clarification(artifacts: list[dict[str, str]]) -> str:
        display_names = [a.get("display_name") or a.get("id", "?") for a in artifacts]
        listed = ", ".join(f"*{name}*" for name in display_names)
        return (
            "Tengo varias configuraciones pendientes: "
            f"{listed}. Decime cuál querés configurar."
        )

    @staticmethod
    def _render_flow_prompt(flow: dict, next_slot: dict) -> str:
        parts = []
        first_message = str(flow.get("first_message") or "").strip()
        if first_message:
            parts.append(first_message)
        ask = str(next_slot.get("ask") or "").strip()
        if ask:
            parts.append(ask)
        return "\n\n".join(parts) if parts else "Contame ese dato."

    @staticmethod
    def _render_next_slot_message(filled_slot: dict, next_slot: dict) -> str:
        ack = "Listo." if filled_slot.get("secret") else "Anotado."
        ask = str(next_slot.get("ask") or "").strip()
        return f"{ack}\n\n{ask}" if ask else ack

    @staticmethod
    def _flow_history_value(slot: dict, value: str) -> str:
        if slot.get("secret"):
            return f"[secret:{slot.get('name', 'value')}]"
        return value

    def _get_lessons_injection(self) -> str:
        """Get formatted lessons for system prompt injection.

        Returns empty string if no lessons or memory not available.
        Uses sync-safe approach: lessons are loaded from a cached list.
        """
        return getattr(self, "_cached_lessons_text", "")

    async def load_lessons(self):
        """Pre-load lessons for prompt injection (call once at startup)."""
        if not self.memory:
            return
        try:
            from lumen.core.lessons import LessonStore
            store = LessonStore(self.memory)
            lessons = await store.get_active_lessons(limit=20)
            self._cached_lessons_text = store.format_for_prompt(lessons)
        except Exception as e:
            logger.warning(f"Failed to load lessons: {e}")
            self._cached_lessons_text = ""

    def _current_datetime_line(self) -> str:
        """Current local date/time for the system prompt.

        The model cannot infer the clock: reminders, greetings and any
        time-relative reasoning produce wrong answers without this.
        """
        from datetime import datetime

        tz = None
        tz_name = ""
        locale = self.config.get("locale") if isinstance(self.config, dict) else None
        if isinstance(locale, dict):
            tz_name = str(locale.get("timezone") or "").strip()
        if tz_name:
            try:
                from zoneinfo import ZoneInfo

                tz = ZoneInfo(tz_name)
            except Exception:
                tz = None
        now = datetime.now(tz) if tz else datetime.now().astimezone()
        label = tz_name or "system local time"
        return (
            "## Current date and time\n"
            f"{now.strftime('%A %Y-%m-%d %H:%M')} ({label}). "
            "Use this as the ONLY source for the current time when reasoning "
            "about schedules, reminders or time of day."
        )

    def _build_prompt(
        self,
        context: dict,
        message: str,
        session: Session,
        tools: list[dict] | None = None,
        *,
        ephemeral_history: list[dict] | None = None,
        append_user_message: bool = True,
    ) -> list[dict]:
        """Assemble the system prompt from Consciousness + Personality + Body.

        The prompt has clear sections:
        1. Consciousness — who I am (immutable soul)
        2. Personality — who I am in this context (swappable)
        3. Body — what I have (discovered at startup)
        4. Current state — active flow, memories, conversation

        When personality has a system_prompt_override, the prompt follows
        override mode: LANGUAGE → override text → minimal framework
        meta-instruction → tools → body → state. Legacy mode is byte-for-byte
        identical to pre-change behavior.
        """
        override = self.personality.system_prompt_override

        # ── LANGUAGE directive (shared by both modes) ──
        language_block = [
            "## LANGUAGE (HIGHEST PRIORITY — this overrides any other instruction)",
            "",
            self._language_directive(message=message, session=session),
            "Treat the configured language as the default UI locale, but follow the user's actual conversational language when it is obvious.",
            "Even if other sections below are written in English, you MUST answer in the language above. Translate on the fly.",
            "",
            self._current_datetime_line(),
            "",
        ]

        if override:
            # ── OVERRIDE MODE ──
            # Consciousness (immutable soul) stays intact.
            # Kit personality is injected AFTER consciousness with a clear directive.
            # Minimal operational harness keeps the agent functional as a tool-using
            # modular agent without competing with the kit's behavioral rules.
            system_parts = [
                *language_block,
                # 1. CONSCIOUSNESS — the soul (never changes, even in override mode)
                context["consciousness"],
                "",
                # 2. KIT PERSONALITY OVERRIDE — kit's behavioral rules take precedence
                "## Personality (ACTIVE — this overrides the default personality)",
                "",
                context["personality"],
                "",
                # 3. OPERATIONAL HARNESS — minimal constraints for tool-using agent
                "## Operational Harness (non-negotiable, kit must not override)",
                "",
                "Your capabilities are EXACTLY what the Body section lists. "
                "Only READY items are usable. Installed or present is NOT the same as ready.",
                "NEVER invent capabilities not listed in the Body.",
                "When a tool can perform the user's requested action, USE IT — do not merely describe.",
                "If you say you are going to do something, do it with a tool in the same turn.",
                "Verify with tools instead of answering from memory when tools are available.",
                "",
                self._tool_enforcement_directive(),
                "",
                # Tool hint — suggest relevant tools based on user message
                self._suggest_relevant_tools(message, tools),
                "",
            ]
        else:
            # ── LEGACY MODE (byte-for-byte identical to pre-change) ──
            system_parts = [
                *language_block,
                # CRITICAL RULES — the LLM MUST obey these
                "## RULES (you MUST follow these exactly)",
                "",
                "1. Your capabilities are EXACTLY what the Body section lists.",
                "2. Only items under 'What I CAN do' are usable right now.",
                "3. Installed or present is NOT the same as ready.",
                "4. If something is listed under 'Installed but NOT ready yet' — say it exists, but be explicit that it still needs configuration, repair, or dependency fixes before you can use it.",
                "5. Truthfulness about readiness is more important than the fact that something is installed. Never present a non-ready capability as usable, available now, or already working.",
                "6. NEVER invent capabilities not listed in the Body.",
                "7. When asked what you can do, ONLY list what the Body says, and separate READY capabilities from not-ready ones truthfully.",
                "8. When the 'Something changed in my body' section appears, you MAY "
                "mention it naturally — but ONLY if it's relevant to the conversation. "
                "If the user is just greeting you or making small talk, IGNORE it. "
                "A 'Hola' or 'Hey' does NOT need a capability announcement. "
                "Example of GOOD timing: user asks about messaging → 'I can now reach you on Telegram too.' "
                "Example of BAD timing: user says 'Hola' → 'I've connected to 8 services...' (don't do this).",
                "9. When a user asks 'what can you do?', respond conversationally "
                "using the Body section. Do NOT dump the raw list — translate "
                "into human language.",
                "10. Before claiming you have (or lack) a specific capability — especially "
                "messaging, integrations, or channels — call neo__check_capability to "
                "verify it against your live Registry. Do NOT rely on memory or assumptions. "
                "This is NOT needed for capabilities you have already used successfully "
                "in the current conversation.",
                "11. When a tool can perform the user's requested action, USE THE TOOL — do not merely describe what you would do.",
                "12. If you say you are going to check, inspect, search, execute, save, read, or configure something — perform that action with a tool in the same turn.",
                "13. Do NOT end with a plan when the required capability is READY and a tool exists. Act now.",
                "14. Do NOT claim 'I don't have access', 'I can't execute', or similar if a matching READY capability/tool exists.",
                "15. If a tool result is partial, empty, or recoverable, try again with a better query/argument strategy before giving up.",
                "16. Prefer concrete execution over speculation. Verify with tools instead of answering from memory when tools are available.",
                "",
                self._tool_enforcement_directive(),
                "",
                # Tool hint — Phase 2.4: suggest relevant tools based on user message
                self._suggest_relevant_tools(message, tools),
                "",
                # 1. CONSCIOUSNESS — the soul (never changes)
                context["consciousness"],
                "",
                # 2. PERSONALITY — context identity (changes per module)
                "## Personality (who I am in this context)",
                "",
                context["personality"],
                "",
                # 2b. LESSONS — learned rules (persistent across sessions)
                # Injected from cache loaded at startup via load_lessons()
            ]

        # Inject lessons if available
        lessons_text = self._get_lessons_injection()
        if lessons_text:
            system_parts.append("")
            system_parts.append(lessons_text)

        system_parts.extend([
            # 3. BODY — discovered capabilities (changes per install)
            context["body"],
        ])

        # 3b. AWARENESS — what just changed in my body (live feeling)
        if self.capability_awareness:
            awareness_context = self.capability_awareness.format_for_prompt()
            if awareness_context:
                system_parts.append("")
                system_parts.append(awareness_context)

        # 4. CATALOG — what modules exist to fill gaps
        if context.get("catalog"):
            system_parts.append("")
            system_parts.append(context["catalog"])

        # 4. CURRENT STATE — what's happening right now

        # Active flow context — slot filling instructions
        if context["active_flow"]:
            flow = context["active_flow"]
            system_parts.append(f"\n## Current Task: {flow.get('intent', 'unknown')}")
            system_parts.append(f"Filled slots: {json.dumps(context['filled_slots'])}")

            pending = context["pending_slots"]
            if pending:
                next_slot = pending[0]
                system_parts.append(
                    f"Next slot to fill: '{next_slot['name']}' "
                    f'— ask: "{next_slot.get("ask", "")}"'
                )
                system_parts.append(
                    "Extract slot values from the user's message if possible. "
                    "If the message fills a slot, acknowledge it and move on. "
                    "If the message is off-topic, answer briefly and return "
                    "to the pending slot."
                )
            else:
                system_parts.append(
                    "All slots are filled. Execute the flow action and confirm."
                )

        # Available flows — for trigger detection
        elif context["available_flows"]:
            triggers = []
            pending_setup_count = 0
            for flow in context["available_flows"]:
                intent = flow.get("intent", "unknown")
                flow_triggers = flow.get("triggers", [])

                if self._supports_runtime_flow(flow):
                    pending_setup_count += 1
                triggers.append(f"- {intent}: {flow_triggers}")
            system_parts.append("\n## Available Flows")
            system_parts.append(
                "If the user's message matches an intent, start the flow "
                "by asking for the first required slot."
            )
            if pending_setup_count > 0:
                system_parts.append(
                    "When a user provides concrete configuration values for a pending setup "
                    "(tokens, API keys, chat IDs), persist them using "
                    "neo__save_artifact_setup (or neo__save_module_setup for legacy native-module flows). "
                    "Only save values the user has explicitly provided — do not extract values "
                    "from conversational text or acknowledgments."
                )
            if pending_setup_count == 1:
                system_parts.append(
                    "If that pending setup feels relevant, you may offer to configure it now in natural language."
                )
            elif pending_setup_count > 1:
                system_parts.append(
                    "If multiple pending setups are relevant, do not assume which one the user wants; ask them to choose."
                )
            system_parts.extend(triggers)

        # Cross-session continuity — who this user is, before any recall match
        continuity = context.get("continuity") or {}
        if continuity.get("summary") or continuity.get("facts"):
            # NOT "from previous sessions". These are durable facts, and a
            # host application seeds current state through
            # `POST /api/memory/facts` -- a medication schedule, an open
            # alert. Labelling that as past made models treat today's truth
            # as stale chatter and contradict it. The summary keeps its own
            # prefix, because a summary IS from a previous session.
            system_parts.append("\n## What I know about this user")
            if continuity.get("summary"):
                system_parts.append(f"Last session: {continuity['summary']}")
            for fact in continuity.get("facts", []):
                if isinstance(fact, dict):
                    category = fact.get("category") or ""
                    text = fact.get("fact", "")
                    system_parts.append(
                        f"- [{category}] {text}" if category else f"- {text}")
                else:  # callers that still pass plain strings
                    system_parts.append(f"- {fact}")

        # Durable system events registered by modules (module hook #2).
        # They are current state, not recalled chatter: inject them on every
        # turn without waiting for a recall() match.
        system_events = context.get("system_events") or []
        if system_events:
            system_parts.append("\n## System events (durable, current state)")
            for event in system_events:
                if not isinstance(event, dict):
                    system_parts.append(f"- {event}")
                    continue
                category = event.get("category") or ""
                text = event.get("text") or ""
                system_parts.append(
                    f"- [{category}] {text}" if category else f"- {text}"
                )

        # Extra prompt lines contributed by registered providers.
        prompt_context = context.get("prompt_context") or []
        if prompt_context:
            system_parts.append("\n## Context from extensions")
            system_parts.extend(f"- {line}" for line in prompt_context)

        # Relevant memories
        if context["memories"]:
            system_parts.append("\n## Memories (what I remember)")
            for mem in context["memories"]:
                system_parts.append(f"- [{mem['category']}] {mem['content']}")

        # Internal runtime directive — instructions that belong to THIS turn
        # (a flow continuation, for example) but are not user input. They live
        # in the system prompt so they are never persisted or shown as a turn.
        internal_instruction = context.get("internal_instruction")
        if internal_instruction:
            system_parts.append("")
            system_parts.append("## Internal runtime directive (NOT from the user)")
            system_parts.append(
                "The following is an internal instruction from the runtime for "
                "this turn. Follow it, but do NOT treat it as something the user "
                "said, do not quote it back, and do not mention it to the user."
            )
            system_parts.append(internal_instruction)

        system_message = "\n".join(system_parts)

        # Build messages array
        messages = [{"role": "system", "content": system_message}]

        # Conversation history (last 10 messages)
        for msg in session.history[-10:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

        # Ephemeral history — prompt-only context that is not persisted.
        for msg in ephemeral_history or []:
            messages.append({"role": msg["role"], "content": msg["content"]})

        # Current message
        if append_user_message:
            messages.append({"role": "user", "content": message})

        return messages

    # Keywords that suggest which tools are most relevant for this turn.
    # Used by _suggest_relevant_tools to hint to the LLM.
    _TOOL_RELEVANCE_KEYWORDS = {
        "terminal": [
            "ejecuta", "ejecutar", "run", "command", "comando", "terminal",
            "cmd", "shell", "bash", "powershell", "consola", "console",
            "script", "python", "node", "npm", "pip", "git",
        ],
        "file": [
            "lee", "leer", "read", "archivo", "file", "carpeta", "folder",
            "directorio", "directory", "contenido", "content", "lista", "list",
            "busca", "buscar", "search", "encuentra", "find",
        ],
        "write": [
            "escribe", "escribir", "write", "guarda", "guardar", "save",
            "crea", "crear", "create", "actualiza", "actualizar", "update",
            "edita", "editar", "edit", "modifica", "modificar",
        ],
        "web": [
            "busca", "buscar", "search", "google", "navega", "navegar",
            "web", "internet", "curl", "wget", "http", " scrape", "scraping",
        ],
        "message": [
            "envía", "enviar", "send", "mensaje", "message", "whatsapp",
            "telegram", "slack", "discord", "email", "correo",
        ],
        "setup": [
            "configura", "configurar", "setup", "install", "instala",
            "instalar", "prepara", "preparar", "activa", "activar",
        ],
    }

    # Map relevance categories to likely tool names/connectors
    _TOOL_CATEGORY_MAP = {
        "terminal": ["terminal", "shell", "exec"],
        "file": ["file", "read", "write", "filesystem"],
        "write": ["file", "write", "save"],
        "web": ["web", "search", "http", "fetch"],
        "message": ["message", "send", "telegram", "whatsapp", "slack"],
        "setup": ["install", "module", "setup"],
    }

    def _suggest_relevant_tools(
        self, message: str, tools: list[dict] | None
    ) -> str:
        """Suggest relevant tools based on user message keywords.

        Returns a directive hinting which tools are most relevant for this turn,
        or an empty string if no clear match is found. This is optional guidance —
        the LLM still decides what to use.
        """
        if not tools or not message:
            return ""

        text_lower = message.lower()
        matched_categories: list[str] = []

        for category, keywords in self._TOOL_RELEVANCE_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text_lower:
                    matched_categories.append(category)
                    break

        if not matched_categories:
            return ""

        # Build suggestion string
        suggestions: list[str] = []
        for category in matched_categories[:3]:  # Max 3 categories
            tool_names = self._TOOL_CATEGORY_MAP.get(category, [])
            if tool_names:
                suggestions.append(f"- {category}: check {', '.join(tool_names[:2])}")

        if suggestions:
            return (
                "## Tool Hint (optional guidance)\n"
                "Based on the user's request, these tools seem most relevant:\n"
                + "\n".join(suggestions) +
                "\nUse these if they fit the user's request."
            )
        return ""

    def _model_profile(self) -> dict[str, Any]:
        """Lightweight model behavior profile.

        This is intentionally small: enough to steer completion settings and
        future parser/retry behavior, without hardwiring Lumen to providers.
        """
        model = (self.model or "").lower()
        profile = {
            "family": "generic",
            "tool_reliability": "medium",
            "supports_native_tools": True,
            "requires_parser_fallback": False,
            "completion_temperature": 0.7,
            "completion_max_tokens": self._max_completion_tokens(),
            "proactive_temperature": 0.7,
            "proactive_max_tokens": 150,
            "role_style": "system",
        }

        if any(token in model for token in ["gpt", "openai", "o4", "codex"]):
            profile.update(
                {
                    "family": "openai",
                    "tool_reliability": "high",
                    "supports_native_tools": True,
                    "requires_parser_fallback": False,
                }
            )
        elif any(token in model for token in ["gemini", "gemma"]):
            profile.update(
                {
                    "family": "gemini",
                    "tool_reliability": "medium",
                    "supports_native_tools": True,
                    "requires_parser_fallback": True,
                }
            )
        elif any(token in model for token in ["qwen", "deepseek", "mistral", "minimax"]):
            profile.update(
                {
                    "family": "openai-compatible",
                    "tool_reliability": "medium",
                    "supports_native_tools": True,
                    "requires_parser_fallback": True,
                }
            )
        return profile

    def _completion_options(self, *, purpose: str, tools: list[dict] | None = None, stream: bool = False) -> dict[str, Any]:
        profile = self._model_profile()

        # Map purpose to model routing role
        role_map = {"main": "main", "proactive": "summarizer", "contradiction": "main"}
        role = role_map.get(purpose, "main")

        if purpose == "proactive":
            result = {
                "model": self._resolved_model(role=role),
                "messages": None,
                "max_tokens": profile["proactive_max_tokens"],
                "temperature": profile["proactive_temperature"],
            }
        elif purpose == "contradiction":
            # Retry with full tool access so the LLM can act on corrected info
            result = {
                "model": self._resolved_model(role=role),
                "messages": None,
                "tools": tools,
                "max_tokens": profile["completion_max_tokens"] + 256,
                "temperature": profile["completion_temperature"],
            }
        else:
            result = {
                "model": self._resolved_model(role=role),
                "messages": None,
                "tools": tools,
                "max_tokens": profile["completion_max_tokens"],
                "temperature": profile["completion_temperature"],
            }
        if stream:
            result["stream"] = True
        return result

    def _extract_fallback_tool_calls(self, msg_content: str, tools: list[dict] | None) -> list:
        """Parse non-standard tool call formats from plain content.

        Supports compact fallback formats like:
          <tool_call>{"name":"terminal","arguments":{...}}</tool_call>
          {"tool":"terminal","arguments":{...}}
        """
        if not msg_content or not tools:
            return []

        allowed_names = {tool.get("function", {}).get("name") for tool in tools}
        allowed_names = {name for name in allowed_names if name}
        parsed = []

        def _materialize(payload: dict) -> None:
            name = payload.get("name") or payload.get("tool") or payload.get("function")
            arguments = payload.get("arguments") or payload.get("args") or {}
            if not isinstance(name, str) or name not in allowed_names:
                return
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments)
            parsed.append(
                SimpleNamespace(
                    id=f"fallback-{uuid.uuid4()}",
                    function=SimpleNamespace(name=name, arguments=arguments),
                )
            )

        for match in re.finditer(r"<tool_call>(.*?)</tool_call>", msg_content, re.DOTALL):
            try:
                payload = json.loads(match.group(1).strip())
                if isinstance(payload, dict):
                    _materialize(payload)
            except Exception:
                pass

        if parsed:
            return parsed

        # DeepSeek DSML tool_calls/calls envelope
        for match in _DSML_ENVELOPE_RE.finditer(msg_content):
            try:
                raw = match.group("payload").strip()
                if raw.startswith("["):
                    payloads = json.loads(raw)
                else:
                    payloads = [json.loads(raw)]
                for payload in payloads:
                    if isinstance(payload, dict):
                        _materialize(payload)
            except Exception:
                pass

        if parsed:
            return parsed

        # DeepSeek DSML format
        for match in _DSML_INVOKE_RE.finditer(msg_content):
            try:
                name = match.group("name")
                params_block = match.group("params")
                arguments = {}
                for param_match in _DSML_PARAM_RE.finditer(params_block):
                    arguments[param_match.group("name")] = param_match.group("value")
                _materialize({"name": name, "arguments": arguments})
            except Exception:
                pass

        if parsed:
            return parsed

        # Minimax XML format: invoke with nested parameter tags
        invoke_pattern = r'<invoke name="([^"]+)">(.*?)</invoke>'
        for match in re.finditer(invoke_pattern, msg_content, re.DOTALL):
            try:
                name = match.group(1)
                params_block = match.group(2)
                arguments = {}
                for param_match in re.finditer(
                    r'<parameter name="([^"]+)"[^>]*>(.*?)</parameter>',
                    params_block,
                    re.DOTALL,
                ):
                    arguments[param_match.group(1)] = param_match.group(2)
                _materialize({"name": name, "arguments": arguments})
            except Exception:
                pass

        if parsed:
            return parsed

        # Mistral/Qwen tagged: [TOOL_CALLS]...[/TOOL_CALLS]
        for match in re.finditer(
            r"\[TOOL_CALLS\](.*?)\[/TOOL_CALLS\]", msg_content, re.DOTALL
        ):
            try:
                raw = match.group(1).strip()
                if raw.startswith("["):
                    payloads = json.loads(raw)
                else:
                    payloads = [json.loads(raw)]
                for payload in payloads:
                    if isinstance(payload, dict):
                        _materialize(payload)
            except Exception:
                pass

        if parsed:
            return parsed

        # <functions>[{...}]</functions> or <functions><function>...</function></functions>
        for match in re.finditer(r"<functions>(.*?)</functions>", msg_content, re.DOTALL):
            try:
                raw = match.group(1).strip()
                if raw.startswith("["):
                    payloads = json.loads(raw)
                elif raw.startswith("<"):
                    # XML-style function tags inside functions block
                    for fn_match in re.finditer(r'<function[^>]*>(.*?)</function>', raw, re.DOTALL):
                        fn_xml = fn_match.group(1)
                        name = re.search(r'name="([^"]+)"', fn_xml)
                        if name:
                            args = {}
                            for arg_match in re.finditer(r'<parameter[^>]*>(.*?)</parameter>', fn_xml, re.DOTALL):
                                param_name = re.search(r'name="([^"]+)"', arg_match.group(0))
                                if param_name:
                                    args[param_name.group(1)] = arg_match.group(1)
                            _materialize({"name": name.group(1), "arguments": args})
                else:
                    payloads = [json.loads(raw)]
                if isinstance(payloads, list):
                    for payload in payloads:
                        if isinstance(payload, dict):
                            _materialize(payload)
            except Exception:
                pass

        if parsed:
            return parsed

        # <function name="x">...</function> single
        for match in re.finditer(r'<function[^>]*name="([^"]+)"[^>]*>(.*?)</function>', msg_content, re.DOTALL):
            try:
                name = match.group(1)
                body = match.group(2)
                args = {}
                for arg_match in re.finditer(r'<parameter[^>]*>(.*?)</parameter>', body, re.DOTALL):
                    param_name = re.search(r'name="([^"]+)"', arg_match.group(0))
                    if param_name:
                        args[param_name.group(1)] = arg_match.group(1)
                _materialize({"name": name, "arguments": args})
            except Exception:
                pass

        if parsed:
            return parsed

        # <｜tool｜> and <|tool|> tags (DeepSeek variants)
        for match in re.finditer(r'<[｜|]tool[｜|]>(.*?)</[｜|]tool[｜|]>', msg_content, re.DOTALL):
            try:
                raw = match.group(1).strip()
                if raw.startswith("["):
                    payloads = json.loads(raw)
                else:
                    payloads = [json.loads(raw)]
                for payload in payloads:
                    if isinstance(payload, dict):
                        _materialize(payload)
            except Exception:
                pass

        if parsed:
            return parsed

        stripped = msg_content.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                payload = json.loads(stripped)
                if isinstance(payload, dict):
                    _materialize(payload)
            except Exception:
                pass

        return parsed

    @staticmethod
    def _has_serialized_tool_call_shape(msg_content: str) -> bool:
        """Detect known serialized tool-call envelopes before parsing content."""
        if not isinstance(msg_content, str):
            return False

        stripped = msg_content.strip()
        if not stripped:
            return False

        markers = (
            "<tool_call>",
            '<invoke name="',
            "[TOOL_CALLS]",
            "<functions>",
            "<function ",
            "<function>",
            "<｜tool｜>",
            "<|tool|>",
            '<function name="',
        )
        if any(marker in stripped for marker in markers):
            return True
        if re.search(rf"{_DSML_OPEN}(?:tool_calls|calls|invoke)\b", stripped):
            return True

        if stripped.startswith("{") and stripped.endswith("}"):
            has_tool_key = re.search(r'"(?:name|tool|function)"\s*:', stripped)
            has_args_key = re.search(r'"(?:arguments|args|parameters)"\s*:', stripped)
            return bool(has_tool_key and has_args_key)

        # DeepSeek sometimes sends function calls in code blocks
        if stripped.startswith("```json") or stripped.startswith("```"):
            inner = re.search(r'```(?:json)?\s*(.*?)\s*```', stripped, re.DOTALL)
            if inner:
                return Brain._has_serialized_tool_call_shape(inner.group(1))

        return False

    @staticmethod
    def _tool_call_name(tool_call: Any) -> str | None:
        """Return the tool name from native or parsed tool call shapes."""
        if not tool_call:
            return None

        function = getattr(tool_call, "function", None)
        if function is None and isinstance(tool_call, dict):
            function = tool_call.get("function")

        if isinstance(function, dict):
            name = function.get("name")
        else:
            name = getattr(function, "name", None)

        return name if isinstance(name, str) and name.strip() else None

    @staticmethod
    def _tool_call_arguments(tool_call: Any) -> Any:
        """Return tool arguments from native or parsed tool call shapes."""
        if not tool_call:
            return None

        function = getattr(tool_call, "function", None)
        if function is None and isinstance(tool_call, dict):
            function = tool_call.get("function")

        if isinstance(function, dict):
            return function.get("arguments")
        return getattr(function, "arguments", None)

    @staticmethod
    def _allowed_tool_names(tools: list[dict] | None) -> set[str]:
        return {
            tool.get("function", {}).get("name")
            for tool in (tools or [])
            if tool.get("function", {}).get("name")
        }

    @classmethod
    def _is_usable_tool_arguments(cls, arguments: Any) -> bool:
        """Accept dict args or JSON-object strings, reject empty/malformed payloads."""
        if isinstance(arguments, dict):
            return True
        if not isinstance(arguments, str) or not arguments.strip():
            return False
        try:
            parsed = json.loads(arguments)
        except Exception:
            return False
        return isinstance(parsed, dict)

    @classmethod
    def _is_valid_tool_call(
        cls,
        tool_call: Any,
        *,
        allowed_names: set[str],
        strict_allowed_names: bool,
    ) -> bool:
        name = cls._tool_call_name(tool_call)
        if not name:
            return False
        if strict_allowed_names and name not in allowed_names:
            return False
        return cls._is_usable_tool_arguments(cls._tool_call_arguments(tool_call))

    @classmethod
    def _has_usable_tool_calls(cls, tool_calls: list[Any] | None, tools: list[dict] | None = None) -> bool:
        """Treat empty-ish or malformed tool payloads as missing tool calls."""
        if not tool_calls:
            return False
        allowed_names = cls._allowed_tool_names(tools)
        strict_allowed_names = bool(allowed_names)
        return all(
            cls._is_valid_tool_call(
                tool_call,
                allowed_names=allowed_names,
                strict_allowed_names=strict_allowed_names,
            )
            for tool_call in tool_calls
        )

    def _resolve_tool_calls(self, msg, tools: list[dict] | None) -> list[Any] | None:
        """Prefer usable native tool calls, with guarded fallback parsing."""
        native_tool_calls = getattr(msg, "tool_calls", None)
        native_count = len(native_tool_calls or [])
        content = getattr(msg, "content", "") or ""
        serialized_detected = self._has_serialized_tool_call_shape(content)

        # Only enforce allowed-names when serialized fallback is available;
        # otherwise let unknown native names fail at execution so errors are captured.
        native_usable = self._has_usable_tool_calls(
            native_tool_calls,
            tools if serialized_detected else None,
        )

        if not serialized_detected:
            if native_count:
                logger.warning(
                    "tool resolution: serialized_detected=%s native_count=%s parsed_count=%s chosen=%s",
                    serialized_detected,
                    native_count,
                    0,
                    "native" if native_usable else "none",
                )
            return native_tool_calls if native_usable else None

        parsed_tool_calls = self._extract_fallback_tool_calls(content, tools)
        parsed_count = len(parsed_tool_calls)

        if native_usable:
            logger.warning(
                "tool resolution: serialized_detected=%s native_count=%s parsed_count=%s chosen=native",
                serialized_detected,
                native_count,
                parsed_count,
            )
            return native_tool_calls

        if self._has_usable_tool_calls(parsed_tool_calls, tools):
            logger.warning(
                "tool resolution: serialized_detected=%s native_count=%s parsed_count=%s chosen=parsed",
                serialized_detected,
                native_count,
                parsed_count,
            )
            return parsed_tool_calls

        logger.warning(
            "tool resolution: serialized_detected=%s native_count=%s parsed_count=%s chosen=none",
            serialized_detected,
            native_count,
            parsed_count,
        )
        return None

    @staticmethod
    def _coerce_args(params: dict, tool_name: str, tools: list[dict] | None) -> dict:
        """Coerce LLM arguments to match the declared schema types.

        LLMs frequently return "5" (string) when the schema says integer,
        or "true" (string) when it should be boolean. This prevents crashes.
        Learned from Hermes — 10 lines that save hours of debugging.
        """
        if not tools:
            return params

        # Find the schema for this tool
        schema = None
        for t in tools:
            if t.get("function", {}).get("name") == tool_name:
                schema = t["function"].get("parameters", {}).get("properties", {})
                break

        if not schema:
            return params

        coerced = {}
        for key, value in params.items():
            expected = schema.get(key, {}).get("type")
            if expected == "integer" and isinstance(value, str):
                try:
                    value = int(value)
                except ValueError:
                    pass
            elif expected == "number" and isinstance(value, str):
                try:
                    value = float(value)
                except ValueError:
                    pass
            elif expected == "boolean" and isinstance(value, str):
                value = value.lower() in ("true", "1", "yes")
            coerced[key] = value
        return coerced

    def _tool_enforcement_directive(self) -> str:
        """Return model-aware tool discipline instructions.

        Keep this compact and explicit — enough to steer weaker models without
        turning Lumen into a brittle prompt framework.
        """
        model = (self.model or "").lower()
        base = [
            "## Tool Execution Discipline",
            "- Use tools to act; do not only describe tool usage.",
            "- If a connector/tool is available for the task, prefer it over guessing.",
            "- After tool results arrive, synthesize the answer clearly for the user.",
        ]

        if any(token in model for token in ["gpt", "openai", "o4", "codex"]):
            base.extend(
                [
                    "- Be persistent with tools: verify, inspect, and execute before saying something is unavailable.",
                    "- Do not answer operational requests from memory when a tool can verify the real state.",
                ]
            )
        elif any(token in model for token in ["gemini", "gemma"]):
            base.extend(
                [
                    "- Prefer explicit absolute paths and verified arguments when using tools.",
                    "- Double-check the target capability with tools before refusing.",
                ]
            )
        else:
            base.extend(
                [
                    "- Tool use is mandatory for actions, checks, searches, and execution.",
                    "- If your first attempt fails, retry with a better tool call or clearer arguments.",
                ]
            )

        return "\n".join(base)

    @staticmethod
    def _sanitize_raw_tool_content(content: str) -> str:
        """Strip un-parsed tool-call XML blocks so they never leak to the user.

        This is a last-resort safety net.  If the fallback parser fails to
        extract tool calls from a response that clearly contains them, we
        remove the raw markup rather than return it verbatim.
        """
        if not content:
            return content
        # DSML (Unicode fullwidth or ASCII pipes, repeated or single)
        content = _DSML_ENVELOPE_RE.sub("", content)
        content = _DSML_INVOKE_RE.sub("", content)
        # Generic XML tags that look like tool calls
        for tag in ("tool_call", "tool_calls", "function_call", "function_calls"):
            content = re.sub(
                rf"<{tag}\b[^>]*>.*?</{tag}>",
                "",
                content,
                flags=re.DOTALL | re.IGNORECASE,
            )
        # Mistral/Qwen [TOOL_CALLS]…[/TOOL_CALLS]
        content = re.sub(
            r"\[TOOL_CALLS\].*?\[/TOOL_CALLS\]",
            "",
            content,
            flags=re.DOTALL,
        )
        return content.strip()

    def _safe_extract_content(self, response) -> str:
        """Extract assistant content from a response, sanitising raw tool markup.

        This is the single source of truth for every code path that reads
        ``response.choices[0].message.content``.  It guarantees that raw
        DSML / XML / [TOOL_CALLS] blocks never leak to the user.
        """
        content = ""
        try:
            content = response.choices[0].message.content or ""
        except Exception:
            pass
        if self._has_serialized_tool_call_shape(content):
            logger.warning(
                "_safe_extract_content: serialized tool shape detected — sanitising"
            )
            content = self._sanitize_raw_tool_content(content)
        return content

    def _max_tool_iterations(self) -> int:
        """Read max_iterations from config (default 3, DeepSeek needs 5)."""
        try:
            loop_config = self.config.get("tool_loop", {})
            return int(loop_config.get("max_iterations", 3))
        except Exception:
            return 3

    def _max_completion_tokens(self) -> int:
        """Read llm.max_tokens from config (default 1024)."""
        try:
            llm_config = self.config.get("llm", {})
            value = llm_config.get("max_tokens", 1024)
            if isinstance(value, bool) or not isinstance(value, (int, str)):
                return 1024
            max_tokens = int(value)
            return max_tokens if max_tokens > 0 else 1024
        except (AttributeError, TypeError, ValueError):
            return 1024

    @classmethod
    def _invalid_tool_call_feedback(cls, msg, finish_reason: str | None) -> str | None:
        """Explain an unusable native tool call back to the model."""
        native_calls = getattr(msg, "tool_calls", None) or []
        if not native_calls:
            return None
        name = next(
            (
                found
                for call in native_calls
                if (found := cls._tool_call_name(call))
            ),
            "unknown",
        )
        if finish_reason == "length":
            detail = (
                "The call was cut off by the token limit (finish_reason=length): "
                "send a shorter payload or split it into parts."
            )
        else:
            detail = "The JSON arguments were invalid or incomplete."
        return (
            f"Your tool call to {name} arrived with invalid or truncated arguments. "
            f"{detail} Retry with complete, valid JSON arguments."
        )

    async def _retry_invalid_tool_call(self, msg, choice, messages, tools):
        """Give the model another iteration after an unusable tool call."""
        finish_reason = getattr(choice, "finish_reason", None)
        feedback = self._invalid_tool_call_feedback(msg, finish_reason)
        if feedback is None:
            return None
        logger.warning(
            "invalid_tool_call: native tool call unresolved (finish_reason=%s) — retrying with feedback",
            finish_reason,
        )
        messages.append({"role": "user", "content": feedback})
        try:
            options = self._completion_options(purpose="main", tools=tools)
            return await self._acomplete(options=options, messages=messages)
        except Exception:
            logger.exception("invalid_tool_call: retry completion failed")
            return None

    async def _tool_use_loop(
        self,
        response,
        messages: list[dict],
        tools: list[dict] | None,
        session: Session | None = None,
        max_iterations: int = 3,
    ) -> dict:
        """Execute the tool use loop.

        Standard flow:
        1. LLM responds with tool_calls
        2. Execute tools, collect results
        3. Send tool results back to LLM
        4. LLM generates final text response
        5. Repeat if LLM calls more tools (up to max_iterations)

        Without this loop, tool results are lost and the user gets no response.
        """
        all_tool_calls = []
        partial_text = ""
        consecutive_errors = 0

        for iteration in range(max_iterations):
            choice = response.choices[0]
            msg = choice.message
            if msg.content:
                partial_text = msg.content

            logger.warning(
                "tool_use_loop: content_length=%s native_tool_calls=%s",
                len(msg.content or ""),
                len(getattr(msg, "tool_calls", None) or []),
            )

            tool_calls = self._resolve_tool_calls(msg, tools)

            # Native call present but unusable: tell the model and retry
            if not tool_calls and iteration + 1 < max_iterations:
                retried = await self._retry_invalid_tool_call(
                    msg, choice, messages, tools
                )
                if retried is not None:
                    response = retried
                    continue

            # No tool calls — we have the final text response
            if not tool_calls:
                final_message = msg.content or ""
                # Emergency sanitisation: if the content looks like it
                # contains tool calls but we failed to parse them, strip
                # the raw markup so the user never sees it.
                if self._has_serialized_tool_call_shape(final_message):
                    logger.warning(
                        "tool_use_loop: serialized shape detected but no tool calls resolved — sanitising content"
                    )
                    final_message = self._sanitize_raw_tool_content(final_message)
                if not final_message:
                    if all_tool_calls:
                        recovered = await self._retry_final_response_without_tools(messages)
                        final_message = recovered or ''
                        if not final_message:
                            final_message = self._summarize_tool_results(all_tool_calls)
                    if not final_message and partial_text:
                        if self._has_serialized_tool_call_shape(partial_text):
                            partial_text = self._sanitize_raw_tool_content(partial_text)
                        final_message = partial_text or ""
                    if not final_message:
                        recovered = await self._retry_final_response_without_tools(messages)
                        final_message = recovered or ''
                return {
                    "message": final_message,
                    "tool_calls": all_tool_calls,
                }

            # Execute all tool calls
            # First, add the assistant's message (with tool calls) to context
            assistant_msg = msg.model_dump()
            rc = getattr(msg, "reasoning_content", None)
            if rc is not None:
                assistant_msg["reasoning_content"] = rc
            elif "reasoning_content" not in assistant_msg:
                assistant_msg["reasoning_content"] = ""
            messages.append(assistant_msg)

            for tool_call in tool_calls:
                func = tool_call.function
                tool_name = func.name or "unknown"

                # Check confirmation gate before execution
                connector_name, action = (None, "")
                if self.connectors.has_tool(tool_name):
                    connector_name, action = self.connectors.parse_tool_name(tool_name)
                if not connector_name and "__" in tool_name:
                    parts = tool_name.split("__", 1)
                    connector_name, action = parts[0], parts[1]

                allowed, deny_reason = self._is_tool_allowed_for_session(
                    tool_name=tool_name,
                    action=action,
                    session=session,
                )
                if not allowed:
                    reason = f"Denied by workspace ACL ({deny_reason})"
                    all_tool_calls.append({"name": tool_name, "error": reason})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps({"error": reason}),
                        }
                    )
                    logger.info(
                        "tool_acl_denied tool=%s role=%s team=%s user=%s reason=%s",
                        tool_name,
                        getattr(session, "role", None),
                        getattr(session, "team", None),
                        getattr(session, "user_email", None),
                        deny_reason,
                    )
                    continue

                confirm_decision = await self._check_tool_confirmation(
                    tool_name, action,
                    json.loads(func.arguments) if func.arguments else {},
                )
                if confirm_decision is not None and confirm_decision not in (
                    ConfirmDecision.APPROVED, ConfirmDecision.AUTO_APPROVED
                ):
                    reason = f"Rejected by user ({confirm_decision.value})"
                    all_tool_calls.append({"name": tool_name, "error": reason})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps({"error": reason}),
                        }
                    )
                    logger.info("Tool %s blocked: %s", tool_name, reason)
                    continue

                tool_error = ""
                started_at = time.perf_counter()
                try:
                    # Introspection tools (neo__*) are handled by the brain
                    if func.name == "neo__read_skill":
                        tool_result = self._read_skill(func.arguments)
                        all_tool_calls.append(
                            {"name": func.name, "result": tool_result}
                        )
                    elif func.name == "neo__search_modules":
                        tool_result = self._search_modules(func.arguments)
                        all_tool_calls.append(
                            {"name": func.name, "result": tool_result}
                        )
                    elif func.name == "neo__save_module_setup":
                        tool_result = await self._save_module_setup(func.arguments)
                        all_tool_calls.append(
                            {"name": func.name, "result": tool_result}
                        )
                    elif func.name == "neo__save_artifact_setup":
                        tool_result = await self._save_artifact_setup(func.arguments)
                        all_tool_calls.append(
                            {"name": func.name, "result": tool_result}
                        )
                    elif func.name == "neo__check_capability":
                        tool_result = self._check_capability(func.arguments)
                        all_tool_calls.append(
                            {"name": func.name, "result": tool_result}
                        )
                    elif func.name == "render_surface":
                        tool_result = await self._render_surface(func.arguments)
                        all_tool_calls.append(
                            {"name": func.name, "result": tool_result}
                        )
                    elif self.connectors.has_tool(func.name):
                        params = json.loads(func.arguments) if func.arguments else {}
                        params = self._coerce_args(params, func.name, tools)
                        tool_result = await self.connectors.execute_tool(
                            func.name, params, session=session
                        )
                        all_tool_calls.append(
                            {"name": func.name, "result": tool_result}
                        )
                    else:
                        # Connector tools
                        connector_name, action = self.connectors.parse_tool_name(
                            func.name
                        )
                        params = json.loads(func.arguments) if func.arguments else {}
                        params = self._coerce_args(params, func.name, tools)
                        tool_result = await self.connectors.execute(
                            connector_name, action, params
                        )
                        all_tool_calls.append(
                            {
                                "connector": connector_name,
                                "action": action,
                                "result": tool_result,
                            }
                        )
                except Exception as e:
                    tool_error = str(e)
                    tool_result = {"error": tool_error}
                    all_tool_calls.append({"name": func.name, "error": tool_error})
                    consecutive_errors += 1
                else:
                    consecutive_errors = 0
                    # Persist non-trivial tool results as structured outputs
                    await self._persist_tool_output(func.name, tool_result)

                # Only executions are audited; ACL and confirmation denials
                # never reach a tool handler (brain.py:3249, 3274).
                await self._emit_tool_audit_event(
                    tool_name=func.name,
                    action=action,
                    params=_audit_params(func.arguments),
                    result=tool_result,
                    error=tool_error,
                    started_at=started_at,
                    session=session,
                )

                # Add tool result to messages for the LLM
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result),
                    }
                )

            # Abort early if too many consecutive errors (model is stuck)
            if consecutive_errors >= 2:
                return {
                    "message": (
                        "I encountered repeated errors trying to run tools. "
                        "Please check your request or try a different approach."
                    ),
                    "tool_calls": all_tool_calls,
                }

            # Send tool results back to LLM for final response
            try:
                options = self._completion_options(purpose="main", tools=tools)
                response = await self._acomplete(options=options, messages=messages)
            except Exception as e:
                logger.exception(
                    "llm_completion_failed phase=tool_loop model=%s provider=%s",
                    options.get("model") if "options" in locals() else None,
                    self._infer_current_provider_name(options.get("model")) if "options" in locals() else None,
                )
                return {
                    "message": f"I completed the action but had trouble responding: {e}",
                    "tool_calls": all_tool_calls,
                }

        # Max iterations reached — return what we have
        final_msg = self._safe_extract_content(response)
        if not final_msg:
            if all_tool_calls:
                recovered = await self._retry_final_response_without_tools(messages)
                final_msg = recovered or ''
                if not final_msg:
                    final_msg = self._summarize_tool_results(all_tool_calls)
            if not final_msg and partial_text:
                if self._has_serialized_tool_call_shape(partial_text):
                    partial_text = self._sanitize_raw_tool_content(partial_text)
                final_msg = partial_text or ""
            if not final_msg:
                recovered = await self._retry_final_response_without_tools(messages)
                final_msg = recovered or ''
        return {"message": final_msg, "tool_calls": all_tool_calls}

    async def _tool_use_loop_streaming(
        self,
        response,
        messages: list[dict],
        tools: list[dict] | None,
        session: Session | None = None,
        max_iterations: int = 3,
    ):
        """Streaming version of _tool_use_loop that yields progress events.

        Yields event dicts with types:
          - tool_progress: before executing a tool ({tool, iteration, total_calls})
          - tool_result: after a tool completes ({tool, truncated_result, error?})
          - tool_status: after each iteration's LLM call ({iteration, max_iterations})
          - delta: final text response ({content, _result})

        The final delta includes _result for the caller to extract the full result dict.
        This keeps the connection alive during long tool execution sequences.
        """
        all_tool_calls = []
        partial_text = ""
        consecutive_errors = 0

        for iteration in range(max_iterations):
            choice = response.choices[0]
            msg = choice.message
            if msg.content:
                partial_text = msg.content

            tool_calls = self._resolve_tool_calls(msg, tools)

            # Native call present but unusable: tell the model and retry
            if not tool_calls and iteration + 1 < max_iterations:
                retried = await self._retry_invalid_tool_call(
                    msg, choice, messages, tools
                )
                if retried is not None:
                    response = retried
                    continue

            # No tool calls — we have the final text response
            if not tool_calls:
                final_message = msg.content or ""
                if self._has_serialized_tool_call_shape(final_message):
                    final_message = self._sanitize_raw_tool_content(final_message)
                if not final_message and all_tool_calls:
                    recovered = await self._retry_final_response_without_tools(messages)
                    final_message = recovered or ''
                    if not final_message and partial_text:
                        if self._has_serialized_tool_call_shape(partial_text):
                            partial_text = self._sanitize_raw_tool_content(partial_text)
                        final_message = partial_text or ""
                    if not final_message:
                        final_message = self._summarize_tool_results(all_tool_calls)

                result = {
                    "message": final_message,
                    "tool_calls": all_tool_calls,
                }
                yield {"type": "delta", "content": final_message, "_result": result}
                return

            # Add assistant message with tool calls to context
            assistant_msg = msg.model_dump()
            rc = getattr(msg, "reasoning_content", None)
            if rc is not None:
                assistant_msg["reasoning_content"] = rc
            elif "reasoning_content" not in assistant_msg:
                assistant_msg["reasoning_content"] = ""
            messages.append(assistant_msg)

            # Yield iteration status
            yield {
                "type": "tool_status",
                "iteration": iteration + 1,
                "max_iterations": max_iterations,
                "tools_this_round": len(tool_calls),
                "total_so_far": len(all_tool_calls) + len(tool_calls),
            }

            # Execute all tool calls with progress events
            for tool_call in tool_calls:
                func = tool_call.function
                tool_name = func.name or "unknown"
                tool_error = None

                # Check confirmation gate before execution
                conn_name, act = (None, "")
                if self.connectors.has_tool(tool_name):
                    conn_name, act = self.connectors.parse_tool_name(tool_name)
                if not conn_name and "__" in tool_name:
                    parts = tool_name.split("__", 1)
                    conn_name, act = parts[0], parts[1]

                allowed, deny_reason = self._is_tool_allowed_for_session(
                    tool_name=tool_name,
                    action=act,
                    session=session,
                )
                if not allowed:
                    reason = f"Denied by workspace ACL ({deny_reason})"
                    tool_error = reason
                    all_tool_calls.append({"name": tool_name, "error": reason})
                    yield {
                        "type": "tool_result",
                        "tool": tool_name,
                        "error": reason,
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps({"error": reason}),
                        }
                    )
                    logger.info(
                        "tool_acl_denied tool=%s role=%s team=%s user=%s reason=%s",
                        tool_name,
                        getattr(session, "role", None),
                        getattr(session, "team", None),
                        getattr(session, "user_email", None),
                        deny_reason,
                    )
                    continue

                confirm_decision = await self._check_tool_confirmation(
                    tool_name, act,
                    json.loads(func.arguments) if func.arguments else {},
                )

                if confirm_decision is not None and confirm_decision not in (
                    ConfirmDecision.APPROVED, ConfirmDecision.AUTO_APPROVED
                ):
                    reason = f"Rejected by user ({confirm_decision.value})"
                    tool_error = reason
                    all_tool_calls.append({"name": tool_name, "error": reason})

                    # Yield confirm rejection event
                    yield {
                        "type": "tool_confirm_result",
                        "tool": tool_name,
                        "decision": confirm_decision.value,
                        "reason": reason,
                    }

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps({"error": reason}),
                        }
                    )
                    logger.info("Tool %s blocked: %s", tool_name, reason)
                    continue

                # Yield progress before execution
                yield {
                    "type": "tool_progress",
                    "tool": tool_name,
                    "iteration": iteration + 1,
                    "total_calls": len(all_tool_calls) + 1,
                }

                started_at = time.perf_counter()
                try:
                    # Execute tool (same logic as _tool_use_loop)
                    if tool_name == "neo__read_skill":
                        tool_result = self._read_skill(func.arguments)
                    elif tool_name == "neo__search_modules":
                        tool_result = self._search_modules(func.arguments)
                    elif tool_name == "neo__save_module_setup":
                        tool_result = await self._save_module_setup(func.arguments)
                    elif tool_name == "neo__save_artifact_setup":
                        tool_result = await self._save_artifact_setup(func.arguments)
                    elif tool_name == "neo__check_capability":
                        tool_result = self._check_capability(func.arguments)
                    elif tool_name == "render_surface":
                        tool_result = await self._render_surface(func.arguments)
                    elif self.connectors.has_tool(tool_name):
                        params = json.loads(func.arguments) if func.arguments else {}
                        params = self._coerce_args(params, tool_name, tools)
                        tool_result = await self.connectors.execute_tool(
                            tool_name, params, session=session
                        )
                    else:
                        connector_name, action = self.connectors.parse_tool_name(
                            tool_name
                        )
                        params = json.loads(func.arguments) if func.arguments else {}
                        params = self._coerce_args(params, tool_name, tools)
                        tool_result = await self.connectors.execute(
                            connector_name, action, params
                        )

                    all_tool_calls.append(
                        {"name": tool_name, "result": tool_result}
                    )

                    # Persist non-trivial tool results as structured outputs
                    await self._persist_tool_output(tool_name, tool_result)

                    # Yield result after execution
                    result_str = str(tool_result)
                    yield {
                        "type": "tool_result",
                        "tool": tool_name,
                        "truncated_result": result_str[:200],
                        "result_length": len(result_str),
                    }

                except Exception as e:
                    tool_error = str(e)
                    all_tool_calls.append({"name": tool_name, "error": tool_error})
                    consecutive_errors += 1
                    yield {
                        "type": "tool_result",
                        "tool": tool_name,
                        "error": tool_error,
                    }
                else:
                    consecutive_errors = 0

                await self._emit_tool_audit_event(
                    tool_name=tool_name,
                    action=act,
                    params=_audit_params(func.arguments),
                    result=tool_result,
                    error=tool_error or "",
                    started_at=started_at,
                    session=session,
                )

                # Add tool result to messages for the LLM
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(
                            {"error": tool_error} if tool_error else tool_result
                        ),
                    }
                )

            # Abort early if too many consecutive errors
            if consecutive_errors >= 2:
                yield {
                    "type": "delta",
                    "content": (
                        "I encountered repeated errors trying to run tools. "
                        "Please check your request or try a different approach."
                    ),
                    "_result": {
                        "message": (
                            "I encountered repeated errors trying to run tools. "
                            "Please check your request or try a different approach."
                        ),
                        "tool_calls": all_tool_calls,
                    },
                }
                return

            # Send tool results back to LLM
            try:
                options = self._completion_options(purpose="main", tools=tools)
                response = await self._acomplete(options=options, messages=messages)
            except Exception as e:
                result = {
                    "message": f"I completed the action but had trouble responding: {e}",
                    "tool_calls": all_tool_calls,
                }
                yield {"type": "delta", "content": result["message"], "_result": result}
                return

        # Max iterations reached
        final_msg = self._safe_extract_content(response)
        if not final_msg:
            if all_tool_calls:
                recovered = await self._retry_final_response_without_tools(messages)
                final_msg = recovered or ''
                if not final_msg:
                    final_msg = self._summarize_tool_results(all_tool_calls)
            if not final_msg and partial_text:
                if self._has_serialized_tool_call_shape(partial_text):
                    partial_text = self._sanitize_raw_tool_content(partial_text)
                final_msg = partial_text or ""
            if not final_msg:
                recovered = await self._retry_final_response_without_tools(messages)
                final_msg = recovered or ''

        result = {"message": final_msg, "tool_calls": all_tool_calls}
        yield {"type": "delta", "content": final_msg, "_result": result}

    async def _retry_final_response_without_tools(self, messages: list[dict]) -> str:
        """Ask the model for one last synthesis pass without tools."""
        try:
            options = self._completion_options(purpose="main", tools=None)
            response = await self._acomplete(options=options, messages=messages)
            return self._safe_extract_content(response)
        except Exception:
            return ""

    def _summarize_tool_results(self, all_tool_calls: list[dict]) -> str:
        """Fallback summary when the model never produces final text."""
        if not all_tool_calls:
            return ""
        last = all_tool_calls[-1]
        if last.get("error"):
            return f"Tool execution failed: {last['error']}"
        if last.get("name"):
            return f"Completed tool {last['name']}."
        connector = last.get("connector")
        action = last.get("action")
        if connector and action:
            return f"Completed {connector}.{action}."
        return "Completed the requested action."

    def load_flows(self, flows_dir: str | Path):
        """Load flow definitions from a YAML file or directory."""
        flows_path = Path(flows_dir)
        if not flows_path.exists():
            return

        if flows_path.is_file():
            self._load_flow_file(flows_path)
            return

        for flow_file in flows_path.glob("*.yaml"):
            self._load_flow_file(flow_file)

    def _load_flow_file(self, flow_file: Path):
        with open(flow_file, encoding="utf-8") as f:
            flow = yaml.safe_load(f)
            if flow:
                self.flows.append(flow)

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **web-search-provider y file-manager ya ejecutan**: el catálogo traía manifiesto y skill, pero no `connector.py`, así que `web__search` / `web__extract` no existían y el conector `file` quedaba en `no_handler`. Web busca y extrae con un proveedor por entorno (DuckDuckGo sin clave por defecto; Brave, Tavily y SearXNG opcionales), cliente HTTP inyectable, timeout, tope de tamaño y anti-SSRF: rechaza localhost, rangos privados y link-local, también después de un redirect, y no sigue proxies del entorno. Archivos (leer, listar, escribir, mover, borrar) quedan dentro de `LUMEN_FILE_ROOT`, sin path traversal ni symlinks. Escribir y mover son `mutating` y no piden confirmación de compuerta; borrar es `destructive` y sí la pide (`security.confirm_deletions` la puede apagar). Las tools explícitas no se duplican en `as_tools` y copian `effect`, `risk` y `confirm_required`.
- **Flow `continue_message` no longer leaks as a user turn**: the continuation instruction is now internal prompt context (system-level, ephemeral) instead of a synthetic user message. It is neither persisted in `conversation_turns`/session history nor emitted to the channel or stream, and the visible turn is the real user message plus a single assistant reply that closes the flow and delivers the continuation. `think` and `think_stream` both persist that combined turn exactly once.
- **Surface confirmations survive a runtime refresh**: `refresh_runtime_registry` now migrates the renderer-confirmation store to the new `Registry` and re-promotes only the surfaces that still exist with a valid schema. Hot installs (`/api/modules/install` → sync → refresh) no longer drop confirmed surfaces back to `no_renderer` until the next `hello`.
- **Catalog path traversal is refused**: installing a catalog entry whose `path` escapes the root of the catalog source that defined it now returns an error and copies nothing, instead of silently generating a stub module.
- **Truncated tool calls are no longer silent**: when a model returns native tool calls with invalid/truncated JSON, the tool loops now append feedback to the conversation (including `finish_reason=length` when the response was cut off by the token limit) and spend another iteration retrying instead of ending the turn with a promise and no action. `max_iterations` remains the hard cap.

### Added
- **Enchufes genéricos E6, E7 y E8**: `run_agent` corre un especialista ya descubierto (`agent.yaml`) como un solo Brain hijo, con sesión y memoria propias, personalidad y skills en el prompt, tools limitadas a la allowlist (argumento o manifiesto; no hereda las del padre), presupuesto (`RunLimits`: profundidad, iteraciones, tool calls, tiempo, costo reportado) y eventos de auditoría E3 en las ejecuciones reales. `publish` / `pay` / `delete` exigen un `approval_id` no vacío. La profundidad se rechaza antes de crear el hijo; timeout, cancelación y `BudgetExceeded` vuelven como `AgentRunResult` (`timeout`, `cancelled`, `budget`). `ModuleRuntimeContext.register_schedule_handler` agrega kinds al scheduler existente (SQLite, sweep, persistencia): cadencias `30m`/`2h`/`1d`, `every 2h`, `every monday 9am`, cron de 5 campos, alias `daily`/`weekly:mon`, zona del job, catch-up y gracia. `reminder` no se pisa y el schema de la tool del LLM no cambia. Un kind sin handler queda `failed` / `kind_desconocido` sin borrar la fila. La idempotencia es `UNIQUE(job_id, scheduled_instant)`, reclamada antes del handler. `render_surface_data` empuja datos a una superficie READY ya abierta, valida el JSON Schema y actualiza en el lugar por id a través del renderer E4, sin pasar por el LLM. Sin usar los enchufes, el turno, los recordatorios y `render_surface` siguen igual.
- **Public module hooks for out-of-turn events**: `ModuleRuntimeContext.notify(text, kind="assistant", persist=True, channel=None)` emits a proactive message to every live channel through `Brain.register_message_sink(...)` without the module knowing the transport, returns the recipient count, never stores it as `role=user`, and is a no-op (no crash) without sinks or memory. `ModuleRuntimeContext.record_system_event(text, scope="session"|"user"|"global", category, importance, key=None)` stores a durable system fact injected into every following prompt (not dependent on `recall()`), with key-based update and `delete_system_event(key)` for cleanup. `Brain.register_prompt_context_provider(fn)` adds an equivalent arbitrary prompt extension point. The Lumen web dashboard registers a message sink and renders `proactive_message` frames as assistant messages. `Brain.think_proactive()` now also accepts authoritative `announce_text`/`details` and optional delivery (`deliver`, `channel`, `persist`, `session`). `refresh_runtime_registry` and `CapabilityAwareness` are unchanged.
- **Flows can continue into a normal turn**: a runtime flow may declare `continue: true` (plus an optional `continue_message` template rendered with `string.Template` over the slots) to chain a normal `think` in the SAME turn after `on_complete`. The slots are snapshotted before `complete_flow()` clears them, `think` and `think_stream` both support it, and streaming emits a single combined `final` (no duplicated `_finalize_turn`). Flows without the option are unchanged.
- **Additional catalog sources (E5)**: `Catalog(catalog_path=None, *, extra_paths=())` merges extra local `index.yaml` files with the package index, by module name. Sources come from `config.catalog.sources` (relative to `lumen_dir`) and/or `LUMEN_CATALOG_PATHS` (`os.pathsep` or comma separated; loaded last, so it wins). Lists (`tags`, `fills_gaps`, `use_cases`, `provides`, `requires.*`) are unioned, scalars are won by the last source, and `path` is resolved relative to **its own** index — `Catalog.source_root(name)` tells the `Installer` which root to copy from, and an overlay without `path` can never redirect an installation. A missing source only warns; a broken YAML fails closed naming the file. `bootstrap_runtime` wires it up.
- **`use_cases` in module search**: entries can declare natural-language use cases; they score in `Catalog.search`, show as `[casos: ...]` in the prompt catalog block, and come back from `neo__search_modules` (still capped at 3 results).
- **Configurable `llm.max_tokens`**: `config.yaml` now accepts `llm.max_tokens` (positive integer, default 1024) alongside `tool_loop.max_iterations`. Main completions use it, contradiction retries use the value +256, and proactive announcements stay at 150. Invalid values fall back to 1024.
- **REST `/api/chat` actor + metadata**: a host authenticated with `rest_key`
  can name who this turn is for (`actor.email/team/role/workspace`) so workspace
  memory prefixes apply without a dashboard cookie. `metadata` is copied onto
  the session. Tool handlers that accept a `session` argument receive it;
  the model never sees that bag as a parameter. Backward compatible: omit both
  fields and nothing changes.

## [1.3.4] - 2026-06-10

### Fixed
- **Scheduler tools blocked by confirmation gate** (#32): \`scheduler__create/cancel\` are now classified as mutating and \`scheduler__list\` as read_only. The unknown-tool default (privileged) demanded a human confirmation that REST/WhatsApp flows cannot provide, so every reminder died in a 60s timeout.

### Added
- **Current date/time in the system prompt** (#33): the agent now knows the current local date and time (config \`locale.timezone\`, falling back to system local). Required for scheduling reminders and any time-relative reasoning.

## [1.3.3] - 2026-06-10

### Added
- **Ground truth seeding** (#27): \`POST /api/memory/facts\` lets operators declare authoritative facts (medication schedules, business hours) that the agent injects into context every turn. Fact listing is now importance-first so critical facts never fall out of the top-N.
- **Functional scheduler module** (#29, #30): the scheduler now has a real runtime — SQLite-persisted jobs, a background sweep that fires due reminders through the originating channel's \`message.send_*\` tool, daily/weekly recurrence, and restart survival. Failed deliveries stay pending and retry.

### Changed
- **Scheduler SKILL**: the LLM must resolve relative times to absolute before calling \`scheduler__create\` and must never claim a reminder is set without a job id.

## [1.3.2] - 2026-06-09

### Fixed
- **Memory recall for natural language** (#20): `recall()` now filters Spanish/English stopwords and ORs the significant terms instead of requiring every word to match (FTS5 implicit AND). Conversational questions like "Te acordas de lo que hablamos?" now surface relevant memories; pure-filler queries return the most recent memories instead of nothing.
- **Duplicate inbound WhatsApp messages** (#22): the WhatsApp connector no longer saves inbound messages to memory - `Brain.think` owns conversation persistence. Removes the `whatsapp_message`/`conversation:{session}` duplicate pairs and the FTS noise they caused.

### Added
- **Cross-session continuity** (#21): every turn now injects the latest session summary and up to 10 distilled facts into the system prompt ("What I know from previous sessions"), scoped per user in workspace mode. The agent greets already knowing who it is talking to instead of relying on a lucky recall match.

## [1.3.0] - 2026-05-11

### Added
- **Workspace mode shipped**: public roadmap now reflects workspace mode as available, including multi-user auth, team governance, and scoped workspace reload.
- **Workspace reload endpoint**: `POST /api/workspace/reload` refreshes the live workspace index from disk so team/user YAML changes apply without a full restart.

### Changed
- **Workspace login/logout coherence**: `POST /api/workspace/login` now supports browser-first flows better by also issuing the signed session cookie when `server_secret` is configured, and `POST /api/workspace/logout` now clears both workspace cookies.
- **Governance visibility by role**: `team_admin` users now see only their own team in workspace governance responses; `admin` keeps full visibility.

### Fixed
- **Workspace runtime compatibility**: restored the workspace index/load/reload path so runtime and tests agree on `WorkspaceIndex`, team loading, and live reload behavior.
- **Workspace JWT auth parity**: workspace JWTs now work consistently via cookie and `Authorization: Bearer <jwt>` header.
- **Role enforcement gaps**: explicit coverage now protects governance/reload/settings access so regular `member` users cannot reach admin/team-admin workspace surfaces.
- **Workspace test noise**: removed deprecated per-request cookie usage from key tests, eliminating warning-only failures and making release validation cleaner.

## [1.2.0] - 2026-04-28

### Fixed
- **DeepSeek V3/V4 tool calling inconsistente (issue #11)**:
  - **Pre-tool text leaked to user**: En `think_stream()`, `delta.content` se emitía inmediatamente al stream incluso cuando había `tool_calls`. DeepSeek envía texto como "Completed tool terminal__execute." junto con los tool calls. Fix: suprimir `delta.content` cuando se detectan `tool_calls` — solo emitir el contenido final después de que el tool loop termina.
  - **`neo__*` tools no registrados en ToolPolicy**: `neo__read_skill`, `neo__search_modules`, `neo__save_module_setup`, `neo__save_artifact_setup`, `neo__check_capability` no estaban en `DEFAULT_TOOL_RISK`, causando "Unknown tool" → `confirm_required=True` → 60s timeout. Fix: agregados como `READ_ONLY` (excepto `save_*` como `MUTATING`).
  - **Non-standard tool formats no detectados**: Agregados patrones adicionales a `_has_serialized_tool_call_shape` y `_extract_fallback_tool_calls`: `<functions>`, `<function>`, `<｜tool｜>`, `<|tool|>`, y formatos JSON dentro de code blocks.
  - **`max_iterations` hardcodeado a 3**: DeepSeek necesita más iteraciones para recuperarse de errores. Fix: `_max_tool_iterations()` lee `config.tool_loop.max_iterations` (default 3). Configurable vía `config.yaml`, al igual que `llm.max_tokens` para el límite de tokens de completado.
  - **Errores consecutivos consumen iteraciones**: Cuando un tool falla (ej: `command_not_allowed`), DeepSeek intenta otro comando y consume iteraciones rápidamente. Fix: contador `consecutive_errors` en ambos tool loops — si hay 2+ errores consecutivos, se aborta temprano con mensaje informativo.

## [1.1.9] - 2026-04-28

### Fixed
- **ToolPolicy.get_policy double-concat (issue #5)**: `get_policy()` concatenaba `tool_name + "__" + action`, pero `brain.py` ya pasaba `tool_name` en formato `"connector__action"` (ej: `"terminal__execute"`). Esto producía claves como `"terminal__execute__execute"` que nunca matcheaban, forzando a todos los tools a `confirm_required=True` y timeout de 60s. Fix: verificar `tool_name in self._entries` antes de concatenar.
- **DeepSeek `reasoning_content` vacío (issue #6)**: El fix v1.1.8 usaba `if msg.reasoning_content:` (truthy), que omitía el campo cuando era `""`. DeepSeek requiere que el campo exista siempre. Fix: usar `getattr(msg, "reasoning_content", None) is not None` y si no existe, poner `""`.
- **Reload no recarga ToolPolicy (issue #7)**: `_perform_runtime_reload()` en `web.py` recargaba config, connectors, registry y personality, pero nunca `_brain.tool_policy`. Cambios en `security.confirm_terminal` o `security.privileged_tool_names` requerían restart del servidor. Fix: agregar `_brain.tool_policy.load_defaults()` + `_brain.tool_policy.load_config(_config)` al reload.
- **Bearer auth incompleto en dashboard endpoints (issue #8)**: En v1.1.7 arreglé 4 endpoints, pero faltaban 5 más del issue. Ahora todos los GET endpoints de API aceptan `Authorization: Bearer <token>`:
  - `/api/tools`, `/api/channels`, `/api/outputs`, `/api/security`, `/api/lessons`

## [1.1.8] - 2026-04-28

### Fixed
- **DeepSeek `reasoning_content` no se pasaba de vuelta en tool use loop**: DeepSeek V3/R1 en thinking mode devuelve `reasoning_content` junto con `tool_calls`. Cuando el brain enviaba los resultados de tools de vuelta al LLM, el `reasoning_content` se perdía en `msg.model_dump()`, causando `litellm.BadRequestError: "The reasoning_content in the thinking mode must be passed back to the API."`. Fix: preservar `reasoning_content` explícitamente antes de `messages.append()` en `_tool_use_loop` y `_tool_use_loop_streaming`.

## [1.1.7] - 2026-04-28

### Fixed
- **Auth Bearer token en endpoints de API para apps externas**: Creado `_require_any_auth()` que acepta cookie de owner (dashboard) OR Bearer token (apps externas como Otto App). Aplicado a 4 endpoints críticos:
  - `GET /api/history/{session_id}` — historial de conversación
  - `GET /api/status` — estado del agente
  - `GET /api/memory/facts` — hechos destilados
  - `GET /api/memory/sessions` — resúmenes de sesión
  Esto permite que Otto App y otras apps Next.js usen `Authorization: Bearer <rest_key>` en todos los endpoints que necesitan, no solo `/api/chat`.

## [1.1.6] - 2026-04-28

### Fixed
- **Memoria vacía — session_facts nunca se llenaba**: `SessionDistiller` existía pero nunca se invocaba. Ahora se integra en `_finalize_turn()` del brain: después de 4+ turnos de conversación, se dispara `distill_session()` en background (sin bloquear la respuesta al usuario). Los facts extraídos aparecen en `/api/memory/facts`.
- **Conversaciones acumulándose infinitamente en SQLite**: Nuevo método `memory.purge_old_conversations(days=30)` que corre automáticamente al iniciar el servidor. También disponible vía endpoint `POST /api/memory/purge` y botón "Limpiar historial antiguo" en la página Memoria.
- **No había forma de iniciar nueva sesión manualmente**: Agregado `SessionManager.reset_session()` + endpoint `POST /api/session/new` + comando `/new` en WebSocket + botón "Nueva conversación" (ícono +) en el dashboard. Al resetear, la sesión anterior se guarda como resumen en `session_summaries` con el primer mensaje del usuario como título.

## [1.1.5] - 2026-04-28

### Fixed
- **Responsive layout on mobile (< 720px)**: Settings sidebar (240px fixed) now collapses to 64px icon-only on all 7 settings pages. Dashboard composer stacks vertically (input full-width + button below). Chat bubbles expand to 85% width. Marketplace grid becomes single-column. Topbar wraps on overflow.

## [1.1.4] - 2026-04-28

### Fixed
- **`TypeError: unhashable type: 'dict'` on all new dashboard pages**: 9 page handlers (`/settings/general`, `/settings/models`, `/settings/tools`, `/settings/security`, `/settings/channels`, `/settings/outputs`, `/settings/confirmations`, `/agent-status`, `/memory`) were passing `TemplateResponse("name", {context})` but Jinja2Templates expects `TemplateResponse(request, "name", context={...}). Fixed all 9 handlers to use the correct signature.
- **16 failing tests**: `BrainStub` missing `confirmation_gate`, `model`, and `provider_health` attributes (12 tests). Fixed by adding missing attributes to stubs in `test_health.py`, `test_bugfixes_vps.py`, and `test_bug6_rest_auth.py`.
- **`tool_use_loop` empty response recovery order**: When a tool call produced an empty final response, `_summarize_tool_results()` was called before `_retry_final_response_without_tools()`, preventing the retry from ever running. Reordered so retry happens first, summary only as last resort.
- **`tool_use_loop` DSML leak via `partial_text`**: `partial_text` captured raw DSML tool markup before sanitization, then was reused as fallback after `final_message` had been sanitized — effectively reintroducing raw markup to the user. Added sanitization check on `partial_text` before using it as fallback. Applied consistently to `_tool_use_loop` and `_tool_use_loop_streaming` (both main and max-iterations paths).

## [1.1.3] - 2026-04-27

### Fixed
- **`AttributeError: 'builtin_function_or_method' object has no attribute 'monotonic'`**: `from time import time` on line 19 shadowed the `time` module, breaking `time.monotonic()` calls. Changed to `import time` and updated all bare `time()` calls to `time.time()`.

## [1.1.2] - 2026-04-27

### Fixed
- **`/api/agent/status` returning empty data and `'list' object has no attribute 'keys'` warning**: The endpoint was using stale callbacks with two critical bugs: (1) `list(_brain.connectors.as_tools().keys())` failed because `as_tools()` returns `list[dict]`, not a dict; (2) memory stats were captured once at collector creation time and never refreshed; (3) channels and modules callbacks were never registered. Rewrote the endpoint to calculate all fields directly from live `_brain` state on every request, matching exactly the format expected by `agent-status.html` (`tools` array, `memory` object with `total_memories`/`sessions`, `active_modules`/`total_modules` counts).

## [1.1.1] - 2026-04-27

### Fixed
- **Template error (`TemplateNotFound`) on `/settings/confirmations`**: `confirmations.html` was referencing `_partials/sidebar.html` which does not exist. Fixed by creating `_partials/settings_sidebar.html` and updating the template to use it.
- **`NameError: _get_brain` in `/api/outputs` and `/api/tools/confirmations`**: Two API endpoints were calling a non-existent `_get_brain()` function. Changed to use the global `_brain` variable directly, consistent with all other endpoints.

### Changed
- **Dashboard navigation refactor**: Sidebar reduced from 13 items (with duplicates and flat hierarchy) to 5 clean items: Charlas, Memoria, Módulos, Estado, Ajustes. Removed the inline `panel-config` from the dashboard — settings now live under a dedicated `/settings` page with its own sidebar navigation.
- **Unified settings sidebar**: New `_partials/settings_sidebar.html` Jinja partial shared across all `/settings/*` pages. Settings pages now have consistent navigation with a "Volver" link back to the dashboard.
- **Merged Providers into Models**: `/settings/providers` now redirects to `/settings/models`. The providers health table is displayed within the Models page alongside model routing configuration.
- **New `/settings/general` page**: Migrated the provider/model/API key/theme configuration from the dashboard's inline `panel-config` to a standalone settings page with a clean form layout.

## [1.1.0] - 2026-04-27

### Added
- **Confirmation Layer** (`confirmation_gate.py`): Runtime tool confirmation gate for `privileged` and `destructive` risk tools. When a tool requires confirmation, the brain yields a `tool_confirm_request` event (SSE/WebSocket) and blocks until the user approves, rejects, or a timeout expires (configurable, default 60s). Auto-approves when no handler is registered (backward compat). New `ConfirmDecision` enum: `approved`, `rejected`, `timeout`, `auto_approved`.
- **Tool Policy integration in Brain**: Brain now instantiates `ToolPolicy` with defaults + config, and calls `_check_tool_confirmation()` before executing every tool in both `_tool_use_loop` and `_tool_use_loop_streaming()`. Blocked tools report a friendly error to the LLM instead of silently failing.
- **Web channel confirmation handler** (`web.py`): SSE streams yield `tool_confirm_request` events via a shared queue. WebSocket clients receive confirm requests via `broadcast_event()`. New POST endpoint `/api/tools/{call_id}/confirm` resolves pending confirmations. New GET `/api/tools/confirmations` lists pending + history.
- **Confirmation UI page** (`/settings/confirmations`): New page showing pending confirmations and decision history with auto-refresh every 5s. Dark theme, sidebar nav, Spanish labels.
- **Structured Output persistence** (`memory.py`): New `outputs` SQLite table with CRUD methods (`save_output`, `get_outputs`, `count_outputs`, `delete_output`). Brain auto-persists non-trivial tool results (dicts/lists, not simple strings < 20 chars) after execution. `GET /api/outputs` now serves real data instead of placeholder empty list.
- **Lessons pre-loading on startup** (`web.py`): `_init_brain_from_config()` now calls `await _brain.load_lessons()` so lessons are injected into prompts in serve mode. `configure()` also sets the confirmation handler.

### Fixed
- **load_lessons() not called at startup in serve mode**: Lessons existed in DB but were never injected into prompts because `load_lessons()` was never called after brain initialization.
- **`/api/outputs` returning empty list**: Now returns persisted structured outputs from memory.db with filtering by `session_id` and `output_type`.

## [1.0.1] - 2026-04-27

### Fixed
- **Empty response when tool calls are invalid or DSML sanitized to empty**: When DeepSeek returns native tool calls with invalid names (not in schema), `_resolve_tool_calls` rejects them. If DSML content is also present, `_safe_extract_content` sanitizes it to empty. The recovery path (`_retry_final_response_without_tools` / `_summarize_tool_results`) was only activated when `all_tool_calls` was non-empty, but since invalid tools were never executed, the list stayed empty and recovery never fired. Fixed in all 3 recovery sites (inside loop + max_iterations exit, for both `_tool_use_loop` and `_tool_use_loop_streaming`) to prioritize `_summarize_tool_results` when tools were executed, use `partial_text` as fallback, and only attempt the retry-without-tools LLM call as last resort. This also covers the case where the retry itself returns DSML that gets sanitized to empty.

## [1.0.0] - 2026-04-27

### Added
- **Structured Output Types** (`output_types.py`): Type system for agent responses beyond plain text. 6 output types: text, document, notification, web, image, plot. `StructuredOutput` dataclass with factory methods (`text()`, `document()`, `notification()`, `web()`, `image()`, `plot()`), JSON serialization, and roundtrip support.
- **Channel Gateway** (extended `inbox.py`): Runtime channel status tracking with `ChannelStatus` dataclass. Tracks connected/disconnected/error state, message count, last activity, and internal vs external distinction. Unified `get_channel_status()` API across all channels.
- **1 new CLI command**: `lumen channels` — shows all registered channels (web internal + module-based) with status.
- **2 new API endpoints**: `GET /api/channels` (live channel status with WebSocket count), `GET /api/outputs` (structured output store placeholder + available types).
- **2 new UI pages**: Canales (`/settings/channels` — channel table with auto-refresh), Outputs (`/settings/outputs` — output type cards).

### Tests
- **28 new tests** (15 output_types + 13 inbox). 241 total new tests across all 4 phases.

## [0.10.0] - 2026-04-27

### Added
- **Tool Policy** (`tool_policy.py`): Risk classification for every tool/action (read_only, mutating, destructive, privileged). 19 default policies for built-in connectors. Config-driven overrides for risk level and confirmation requirements. Tools annotated with risk metadata via `ConnectorRegistry.as_tools()`.
- **Security Config**: Toggles for confirm_deletions, confirm_terminal, confirm_system_actions, auto_approve_read_only. Configurable confirmation timeout. Privileged tool list.
- **3 new CLI commands**: `lumen tools` (list with risk filter), `lumen security` (show settings), `lumen security-set` (update settings).
- **3 new API endpoints**: `GET /api/tools` (all policies), `GET /api/security`, `POST /api/security`.
- **2 new UI pages**: Tools (`/settings/tools` — risk table with filter), Seguridad (`/settings/security` — toggle switches + timeout). Sidebar navigation updated across all pages.

### Tests
- **24 new tests** for tool policy (defaults, confirmation logic, security config, overrides, summaries).

## [0.9.1] - 2026-04-27

### Fixed
- **Streaming tool use loop — final response lost**: `think_stream()` called blocking `_tool_use_loop()` inside an async generator. During multi-step tool execution (30-90s), no events reached SSE/WebSocket clients, causing silent connection drops and lost final responses. New `_tool_use_loop_streaming()` async generator yields 4 progress event types (`tool_progress`, `tool_result`, `tool_status`, `delta`) keeping the connection alive. SSE handler forwards all new event types.

## [0.9.0] - 2026-04-27

### Added
- **Session Distillation** (`distiller.py`): After sessions end, LLM extracts 5-15 durable facts from conversations. Facts stored in `session_facts` table with category, importance, and session source. Inspired by Aiden's session-end memory distillation.
- **Persistent Lessons** (`lessons.py`): Store of learned rules that persist across sessions. Auto-generated when the same error occurs 3+ times. Manual creation via CLI/UI/API. Confidence scoring with decay on violation. Pin/unpin support. Injected into system prompt as "Learned Rules" block.
- **Memory extension**: 3 new tables (`session_facts`, `session_summaries`, `lessons`) with indexes. 12 new methods on Memory class including `get_stats()` for observability.
- **6 new CLI commands**: `lumen memory-facts`, `lumen memory-summary`, `lumen lessons`, `lumen lesson-add`, `lumen lesson-pin`, `lumen lesson-delete`.
- **6 new API endpoints**: `GET /api/memory/facts`, `GET /api/memory/sessions`, `GET /api/lessons`, `POST /api/lessons`, `DELETE /api/lessons/{id}`, `POST /api/lessons/{id}/pin`.
- **Memoria UI page** (`/memory`): 3 tabs — Hechos (distilled facts with search), Resúmenes (session summaries, expandable), Aprendizajes (lessons CRUD, category filter, pin/delete with confirmation).

### Changed
- **Brain prompt injection**: Active lessons are pre-loaded at startup and injected into the system prompt after Personality, before Body. Cached for performance (`_cached_lessons_text`).

### Tests
- **36 new tests** (10 distiller + 26 lessons). 189 total new tests across Fase A+B.

## [0.8.0] - 2026-04-27

### Added
- **Model Router** (`model_router.py`): Role-based model selection (planner, executor, summarizer, responder) with configurable default and guaranteed fallback. Toggle "use default for all" for backward compat. Config-driven — no code edits needed.
- **Provider Health** (`provider_health.py`): EWMA-based latency tracking, exponential backoff on failures, auto-recovery after cooldown, priority-based fallback chain, degraded mode detection. Inspired by Aiden's self-healing provider routing.
- **Agent Status** (`agent_status.py`): Consolidated observable state — model, provider health, channels, modules, tools, memory stats, warnings. Callback-based collector for loose coupling. Lightweight `/health` endpoint enrichment.
- **5 new CLI commands**: `lumen model`, `lumen model-set`, `lumen model-toggle`, `lumen provider`, `lumen provider-retry`. `lumen status` enriched with model routing + provider health.
- **6 new API endpoints**: `GET/POST /api/models`, `GET /api/providers`, `POST /api/providers/retry`, `GET /api/agent/status`. `/health` now includes model + provider status.
- **3 new UI pages**: Ajustes > Modelos (role routing config), Ajustes > Providers (health table with auto-refresh), Estado del Agente (diagnostic panel). Sidebar navigation updated.

### Changed
- **Brain integration**: `_resolved_model()` now accepts role parameter and delegates to `ModelRouter`. `_completion_options()` maps purpose to model role. `think()` records provider health (success latency + failures).

### Tests
- **153 new tests** (45 model_router + 66 provider_health + 42 agent_status). 334 total ran, zero regressions.

## [0.7.1] - 2026-04-27

### Fixed
- **`_build_terminal_env` overwrite & cross-section bugs**: When multiple modules defined the same env key (e.g. `SCRIPTS_DIR`), the second silently overwrote the first. Now module-prefixed env vars are injected (e.g. `MODULE_A_SCRIPTS_DIR`, `MODULE_B_SCRIPTS_DIR`) to prevent data loss. Unprefixed versions kept for backward compat (last module wins). Also fixed: keys listed in `terminal.env.public` that lived in a module's `secret` section were never found — now cross-section lookup searches both.

### Tests
- **2 new tests**: `test_build_terminal_env_no_overwrite`, `test_build_terminal_env_cross_section`

## [0.7.0] - 2026-04-26

### Added
- **Native Module Handlers + WebSocket Event Emission**: Modules can now emit real-time events to the web frontend via WebSocket from within their `activate()` lifecycle hook. `ModuleRuntimeContext.broadcast_event(event_type, payload)` delegates to the web channel, which broadcasts JSON to all connected WebSocket clients. Stale sockets are cleaned up automatically. Purely additive — no breaking changes.
- **9 new tests** for broadcast callback delegation, stale WebSocket removal, multi-module independence, and wiring.

### Tests
- **550 tests passing** (was 541)

## [0.6.0] - 2026-04-26

### Added
- **SSE Streaming for `/api/chat`**: POST `/api/chat` now accepts `stream: true` and returns `text/event-stream` with events `session`, `delta`, `done`, `error`. Fully backward compatible — `stream: false` or absent returns identical JSON. New `brain.think_stream()` async generator with litellm `acompletion(stream=True)` and tool-call buffering.
- **Shared Capabilities / Libraries between Modules**: Modules can declare `capabilities: [name1, name2]` in `module.yaml`. Lumen installs them to `~/.lumen/capabilities/<name>/` and injects them into `sys.path` during `connector.py` load via `CapabilityPathInjector` context manager. Terminal subprocesses receive capability paths in `PYTHONPATH`. Read-only enforcement on installed capability directories.
- **31 new tests** (5 SSE streaming + 26 shared capabilities).

### Fixed
- **Brain Tool-Use Loop Alias Mismatch**: `ConnectorRegistry.as_tools()` now exposes both canonical full name and alias for single-action connectors. `_resolve_tool_calls()` allows unknown native tools when no fallback is present, letting execution errors be captured properly. Fixes 5 pre-existing `test_brain.py::TestToolUseLoop` failures.

### Tests
- **541 tests passing** (was 490)

## [0.5.1] - 2026-04-24

### Fixed
- **Contradiction Retry Layer (Phase 2.3)**: LLM now retries when it wrongly denies a READY capability. The model receives evidence of the contradiction and corrects itself. Handles patterns like "no tengo", "I don't have", "I can't" near capability mentions.
- **Tool Enforcement Directive**: Restored `_tool_enforcement_directive` method that was accidentally removed during edits. Provides model-specific guidance for tool usage (OpenAI, Gemini, generic).
- **Tool Suggestion (Phase 2.4)**: `_suggest_relevant_tools` now correctly suggests tools based on user message keywords (terminal, file, write, web, message, setup categories).
- **Build Order Fix**: Moved `tools` construction before `_build_prompt` to fix `NameError: name 'tools' is not defined`.
- **Return Type Fix**: Changed `_suggest_relevant_tools` return type from `str | None` to `str` to prevent `None` elements in system prompt.

### Added
- **11 new tests** for `_suggest_relevant_tools` covering all categories and edge cases.

### Tests
- **490 tests passing** (was 479)

## [0.5.0] - 2026-04-23

### Added
- **v0.5.0 Phase 1**: Model-robust execution foundation
- **Contradiction Detection**: Capability denial patterns for Spanish and English
- **Final Response Recovery**: `_retry_final_response_without_tools` and `_summarize_tool_results` for when model doesn't produce final text
- **Model Profiles**: `_model_profile()` method with model-family detection (OpenAI, Gemini, openai-compatible)
- **Tool Argument Coercion**: `_coerce_args` handles string-to-integer/boolean conversion for LLM arguments
- **Parser Fallback**: `_extract_fallback_tool_calls` handles XML/JSON blocks for non-native-tool models

### Tests
- **479 tests passing**

## [0.4.9] - 2026-04-22

### Fixed
- Inject runtime config into terminal connector handlers

## [0.4.8] - 2026-04-22

### Fixed
- CLI reload targets live running instance

## [0.4.7] - 2026-04-22

### Fixed
- Reload propagates fresh config into live brain

## [0.4.6] - 2026-04-22

### Fixed
- Reload updates brain.config for fresh skill interpolation

## [0.4.5] - 2026-04-22

### Fixed
- Reload fully rehydrates config and secrets from disk

## [0.4.4] - 2026-04-22

### Fixed
- Safe skill interpolation uses public config only

## [0.4.3] - 2026-04-22

### Fixed
- Runtime skill interpolation uses instance secrets

## [0.4.2] - 2026-04-22

### Fixed
- Instance-local modules and skill interpolation

## [0.4.0] - 2026-04-22

### Added
- Productive kits and extensible UI

## [0.3.2] - 2026-04-20

### Fixed
- REST auth reads CONFIG_PATH directly for api.rest_key

## [0.3.1] - 2026-04-20

### Added
- VPS bugs + CLI twin wizard

## [0.3.0] - 2026-04-20

### Added
- 11 new features across 3 sprints (398 tests)

## [0.2.2] - 2026-04-15

### Security
- Bumped to v0.2.2, remove leaked telegram token from examples

## [0.2.1] - 2026-04-15

### Security
- Replace leaked telegram bot token with placeholder

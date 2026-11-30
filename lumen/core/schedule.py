"""Agenda extensible: recordatorios como hasta ahora, y trabajos de cualquier kind.

El loop sigue viviendo en el módulo scheduler. Un módulo registra un handler
por ``kind`` y el sweep lo despacha. ``kind="reminder"`` no se puede pisar:
crear, listar, cancelar y disparar queda como el scheduler de recordatorios.

La idempotencia es una fila en ``executions`` con ``UNIQUE(job_id,
scheduled_instant)``, escrita antes de llamar al handler. Si el proceso
muere después del reclamo, el mismo instante no se despacha dos veces.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger("lumen.module.scheduler")

MODULE_NAME = "x-lumen-scheduler"
SWEEP_INTERVAL_SECONDS = 30
# A claim still in "claimed" after this long belongs to a dead worker.
STALE_CLAIM_SECONDS = 600
KNOWN_CHANNELS = ("whatsapp", "telegram", "discord", "email")
WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
_WEEKDAY_NAMES = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
    **WEEKDAYS,
}

_INTERVAL_RE = re.compile(r"^(?:every\s+)?(\d+)\s*([mhd])$", re.IGNORECASE)
_EVERY_DOW_RE = re.compile(
    r"^every\s+([a-z]+)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$",
    re.IGNORECASE,
)
_CRON_RE = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)$")

_JOB_EXTRA_COLUMNS = (
    ("kind", "TEXT NOT NULL DEFAULT 'reminder'"),
    ("payload", "TEXT DEFAULT '{}'"),
    ("timezone_name", "TEXT DEFAULT ''"),
    ("catch_up", "INTEGER NOT NULL DEFAULT 0"),
    ("grace_minutes", "INTEGER NOT NULL DEFAULT 15"),
    ("owner", "TEXT DEFAULT ''"),
    ("last_error", "TEXT DEFAULT ''"),
)


class ScheduleHandlerRegistry:
    """Resuelve el handler de un ``kind``. ``reminder`` está reservado."""

    def __init__(self) -> None:
        self._handlers: dict[str, Callable[..., Any]] = {}
        self._owners: dict[str, str] = {}

    def register(self, kind: str, handler: Callable[..., Any], owner: str = "") -> Callable[[], None]:
        key = _normalize_kind(kind)
        if not key:
            raise ValueError("kind is required")
        if key == "reminder":
            raise ValueError("kind 'reminder' is reserved")
        if not callable(handler):
            raise TypeError("schedule handler must be callable")
        current = self._handlers.get(key)
        if current is not None and current is not handler and self._owners.get(key, "") != owner:
            raise ValueError(f"schedule kind '{key}' is already registered by another module")
        self._handlers[key] = handler
        self._owners[key] = owner

        def unregister(key: str = key, handler: Callable[..., Any] = handler) -> None:
            if self._handlers.get(key) is handler:
                self._handlers.pop(key, None)
                self._owners.pop(key, None)

        return unregister

    def resolve(self, kind: str) -> Callable[..., Any] | None:
        return self._handlers.get(_normalize_kind(kind))


def _normalize_kind(kind: str | None) -> str:
    return str(kind or "").strip().lower()


@dataclass(frozen=True)
class Cadence:
    """Una recurrencia ya interpretada. ``once`` no se guarda: es ausencia de cadencia."""

    kind: str
    interval: timedelta | None = None
    weekday: int | None = None
    hour: int | None = None
    minute: int | None = None
    cron: tuple[str, str, str, str, str] | None = None


def parse_cadence(text: str | None) -> Cadence | None:
    """ISO no entra acá. Acepta intervalos, alias, 'every monday 9am' y cron de 5 campos."""
    raw = " ".join(str(text or "").strip().lower().split())
    if not raw:
        return None
    if raw == "daily":
        return Cadence(kind="daily")
    if raw.startswith("weekly:"):
        day = raw.split(":", 1)[1]
        if day not in WEEKDAYS:
            return None
        return Cadence(kind="weekly_alias", weekday=WEEKDAYS[day])
    interval = _INTERVAL_RE.match(raw)
    if interval:
        count = int(interval.group(1))
        if count < 1:
            return None
        unit = interval.group(2).lower()
        span = {"m": timedelta(minutes=count), "h": timedelta(hours=count), "d": timedelta(days=count)}[
            unit
        ]
        return Cadence(kind="interval", interval=span)
    named = _EVERY_DOW_RE.match(raw)
    if named:
        weekday = _WEEKDAY_NAMES.get(named.group(1).lower())
        if weekday is None:
            return None
        hour = int(named.group(2))
        minute = int(named.group(3) or 0)
        ampm = (named.group(4) or "").lower()
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        elif ampm == "" and hour > 23:
            return None
        if hour > 23 or minute > 59:
            return None
        return Cadence(kind="weekly_at", weekday=weekday, hour=hour, minute=minute)
    cron = _CRON_RE.match(raw)
    if cron and _cron_ok(cron.groups()):
        return Cadence(kind="cron", cron=cron.groups())  # type: ignore[arg-type]
    return None


def parse_local_when(when: str | None, tz) -> datetime | None:
    """Fecha local (naive en ``tz``) o ISO con offset. El instante queda en ``tz``."""
    text = str(when or "").strip()
    if not text:
        return None
    normalized = text.replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            parsed = datetime.strptime(normalized, fmt)
        except ValueError:
            continue
        return parsed.replace(tzinfo=tz)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=tz)
    return parsed.astimezone(tz)


def initial_due(cadence: Cadence | None, now: datetime) -> datetime | None:
    """Primer vencimiento estrictamente posterior a ``now`` cuando no hay ancla absoluta."""
    if cadence is None:
        return None
    if cadence.kind == "interval" and cadence.interval is not None:
        return now + cadence.interval
    if cadence.kind == "weekly_at":
        return _next_weekly_at(now, cadence)
    if cadence.kind == "cron" and cadence.cron is not None:
        return _next_cron(cadence.cron, now, now.tzinfo)
    return None


def advance(cadence: Cadence, previous: datetime, now: datetime) -> datetime | None:
    """Siguiente vencimiento después de disparar ``previous``. None si era una sola vez."""
    if cadence.kind == "daily":
        nxt = previous + timedelta(days=1)
        while nxt <= now:
            nxt += timedelta(days=1)
        return nxt
    if cadence.kind == "weekly_alias":
        nxt = previous + timedelta(days=7)
        while nxt <= now:
            nxt += timedelta(days=7)
        return nxt
    if cadence.kind == "interval" and cadence.interval is not None:
        step = cadence.interval
        nxt = previous + step
        guard = 0
        while nxt <= now and guard < 100_000:
            nxt += step
            guard += 1
        return nxt
    if cadence.kind == "weekly_at":
        return _next_weekly_at(max(previous, now), cadence)
    if cadence.kind == "cron" and cadence.cron is not None:
        return _next_cron(cadence.cron, max(previous, now), previous.tzinfo)
    return None


def _next_weekly_at(after: datetime, cadence: Cadence) -> datetime | None:
    tz = after.tzinfo
    start = after.date()
    for offset in range(0, 21):
        day = start + timedelta(days=offset)
        candidate = datetime(
            day.year, day.month, day.day, int(cadence.hour or 0), int(cadence.minute or 0), tzinfo=tz
        )
        if candidate > after and candidate.weekday() == cadence.weekday:
            return candidate
    return None


def _field_values(expr: str, low: int, high: int) -> set[int] | None:
    values: set[int] = set()
    for part in str(expr).split(","):
        piece = part.strip()
        if not piece:
            return None
        step = 1
        if "/" in piece:
            base, step_text = piece.split("/", 1)
            if not step_text.isdigit() or int(step_text) < 1:
                return None
            step = int(step_text)
            piece = base
        if piece == "*":
            start, end = low, high
        elif "-" in piece:
            left, right = piece.split("-", 1)
            if not left.isdigit() or not right.isdigit():
                return None
            start, end = int(left), int(right)
        elif piece.isdigit():
            start = end = int(piece)
        else:
            return None
        if start < low or end > high or start > end:
            return None
        values.update(range(start, end + 1, step))
    return values or None


def _cron_sets(fields: tuple[str, str, str, str, str]):
    minute, hour, dom, month, dow = fields
    return (
        _field_values(minute, 0, 59),
        _field_values(hour, 0, 23),
        _field_values(dom, 1, 31),
        _field_values(month, 1, 12),
        _field_values(dow, 0, 7),
        dom == "*",
        dow == "*",
    )


def _cron_ok(fields: tuple[str, ...]) -> bool:
    if len(fields) != 5:
        return False
    parsed = _cron_sets(fields)  # type: ignore[arg-type]
    return all(item is not None for item in parsed[:5])


def _cron_day_ok(moment: datetime, doms: set[int], dows: set[int], dom_star: bool, dow_star: bool) -> bool:
    dom_ok = moment.day in doms
    cron_dow = (moment.weekday() + 1) % 7
    dow_ok = cron_dow in dows or (cron_dow == 0 and 7 in dows)
    if not dom_star and not dow_star:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


def _next_cron(fields: tuple[str, str, str, str, str], after: datetime, tz) -> datetime | None:
    minutes, hours, doms, months, dows, dom_star, dow_star = _cron_sets(fields)
    if any(item is None for item in (minutes, hours, doms, months, dows)):
        return None
    assert minutes is not None and hours is not None and doms is not None
    assert months is not None and dows is not None
    local_after = after.astimezone(tz)
    cursor = local_after.replace(second=0, microsecond=0)
    if cursor <= local_after:
        cursor += timedelta(minutes=1)
    for _ in range(366 * 2):
        if cursor.month not in months:
            year = cursor.year + (1 if cursor.month == 12 else 0)
            month = 1 if cursor.month == 12 else cursor.month + 1
            cursor = datetime(year, month, 1, 0, 0, tzinfo=tz)
            continue
        if not _cron_day_ok(cursor, doms, dows, dom_star, dow_star):
            nxt = (cursor + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            if nxt <= cursor:
                return None
            cursor = nxt
            continue
        if cursor.hour not in hours:
            later = [hour for hour in sorted(hours) if hour > cursor.hour]
            if later:
                cursor = cursor.replace(hour=later[0], minute=min(minutes), second=0, microsecond=0)
                continue
            nxt = (cursor + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            cursor = nxt
            continue
        if cursor.minute not in minutes:
            later = [minute for minute in sorted(minutes) if minute > cursor.minute]
            if later:
                cursor = cursor.replace(minute=later[0], second=0, microsecond=0)
                continue
            cursor = (cursor.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))
            continue
        return cursor
    return None


def _dump_payload(payload: Any) -> str:
    if payload is None:
        return "{}"
    return json.dumps(payload, ensure_ascii=False, default=str)


def _load_payload(raw: Any) -> Any:
    if not isinstance(raw, str):
        return {} if raw is None else raw
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}


class ExtensibleScheduler:
    """Scheduler de recordatorios, más trabajos con ``kind`` y ``payload``."""

    def __init__(self, context):
        self.context = context
        self.db_path = Path(context.ensure_runtime_dir()) / "scheduler.db"
        self._db: sqlite3.Connection | None = None
        self._loop_task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self.handlers = ScheduleHandlerRegistry()
        self._inflight: set[tuple[str, str]] = set()

    def register_schedule_handler(self, kind: str, handler: Callable[..., Any]) -> Callable[[], None]:
        return self.handlers.register(kind, handler)

    async def init_store(self):
        def _open():
            db = sqlite3.connect(str(self.db_path), check_same_thread=False)
            db.row_factory = sqlite3.Row
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS scheduled_jobs (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    due_at TEXT NOT NULL,
                    recurrence TEXT DEFAULT '',
                    channel TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    fired_at TEXT,
                    metadata TEXT DEFAULT '{}',
                    kind TEXT NOT NULL DEFAULT 'reminder',
                    payload TEXT DEFAULT '{}',
                    timezone_name TEXT DEFAULT '',
                    catch_up INTEGER NOT NULL DEFAULT 0,
                    grace_minutes INTEGER NOT NULL DEFAULT 15,
                    owner TEXT DEFAULT '',
                    last_error TEXT DEFAULT ''
                )
                """
            )
            existing = {row[1] for row in db.execute("PRAGMA table_info(scheduled_jobs)")}
            for name, declaration in _JOB_EXTRA_COLUMNS:
                if name not in existing:
                    db.execute(f"ALTER TABLE scheduled_jobs ADD COLUMN {name} {declaration}")
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS executions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    scheduled_instant TEXT NOT NULL,
                    status TEXT NOT NULL,
                    claimed_at TEXT NOT NULL,
                    error TEXT DEFAULT '',
                    UNIQUE(job_id, scheduled_instant)
                )
                """
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status_due ON scheduled_jobs(status, due_at)"
            )
            db.commit()
            return db

        self._db = await asyncio.to_thread(_open)

    async def close(self):
        if self._loop_task:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None
        if self._db:
            await asyncio.to_thread(self._db.close)
            self._db = None

    def _tz(self):
        locale = (self.context.config or {}).get("locale", {})
        tz_name = locale.get("timezone") if isinstance(locale, dict) else None
        if tz_name:
            try:
                return ZoneInfo(str(tz_name))
            except ZoneInfoNotFoundError:
                logger.warning("Invalid scheduler timezone %s; using system local", tz_name)
        return datetime.now().astimezone().tzinfo

    def _resolve_zone(self, timezone_name: str | None):
        name = str(timezone_name or "").strip()
        if not name:
            return self._tz(), None
        try:
            return ZoneInfo(name), None
        except ZoneInfoNotFoundError:
            return None, "invalid_timezone"

    def _job_tz(self, job: dict):
        zone, _error = self._resolve_zone(job.get("timezone_name") or "")
        return zone or self._tz()

    def _now(self) -> datetime:
        return datetime.now(self._tz())

    def _coerce_now(self, now, tz) -> datetime | None:
        if now is None or now == "":
            return datetime.now(tz)
        if isinstance(now, datetime):
            if now.tzinfo is None:
                return now.replace(tzinfo=tz)
            return now.astimezone(tz)
        if isinstance(now, str):
            return parse_local_when(now, tz)
        return None

    def _parse_when(self, when: str, tz=None) -> datetime | None:
        return parse_local_when(when, tz or self._tz())

    def _hydrate(self, row: sqlite3.Row | dict) -> dict:
        job = dict(row)
        job["payload"] = _load_payload(job.get("payload"))
        job["catch_up"] = bool(job.get("catch_up"))
        job["kind"] = _normalize_kind(job.get("kind")) or "reminder"
        try:
            job["grace_minutes"] = int(job.get("grace_minutes") if job.get("grace_minutes") is not None else 15)
        except (TypeError, ValueError):
            job["grace_minutes"] = 15
        job["scheduled_instant"] = job.get("due_at")
        job["timezone_name"] = str(job.get("timezone_name") or "")
        job["owner"] = str(job.get("owner") or "")
        job["last_error"] = str(job.get("last_error") or "")
        job["recurrence"] = str(job.get("recurrence") or "")
        return job

    async def create_job(
        self,
        text: str = "",
        when: str = "",
        channel: str = "",
        chat_id: str = "",
        recurrence: str = "",
        *,
        kind: str = "reminder",
        payload: Any = None,
        timezone_name: str | None = None,
        catch_up: bool = False,
        grace_minutes: int = 15,
        owner: str = "",
        now: datetime | str | None = None,
        **_ignored,
    ) -> dict:
        kind_name = _normalize_kind(kind) or "reminder"
        text = str(text or "").strip()
        if kind_name == "reminder" and not text:
            return {"error": "text_required"}
        if kind_name != "reminder" and not text and payload is None:
            return {"error": "text_required"}

        tz, tz_error = self._resolve_zone(timezone_name)
        if tz_error:
            return {"error": tz_error}
        try:
            grace = int(grace_minutes)
        except (TypeError, ValueError):
            return {"error": "invalid_grace"}
        if grace < 0:
            return {"error": "invalid_grace"}

        moment = self._coerce_now(now, tz)
        if moment is None:
            return {"error": "invalid_now"}

        recurrence_norm = " ".join(str(recurrence or "").strip().lower().split())
        when_raw = str(when or "").strip()
        cadence = parse_cadence(recurrence_norm) if recurrence_norm else None
        if recurrence_norm and cadence is None:
            return {
                "error": "invalid_recurrence",
                "hint": (
                    "Use 'daily', 'weekly:mon'..'weekly:sun', '30m'/'2h'/'1d', "
                    "'every 2h', 'every monday 9am', or a 5-field cron."
                ),
            }

        due = parse_local_when(when_raw, tz) if when_raw else None
        if when_raw and due is None:
            when_cadence = parse_cadence(when_raw.lower())
            if when_cadence is not None and cadence is None:
                cadence = when_cadence
                recurrence_norm = " ".join(when_raw.strip().lower().split())
            else:
                return {
                    "error": "invalid_when",
                    "hint": "Use 'YYYY-MM-DD HH:MM' in the user's local time.",
                }
        if due is None:
            due = initial_due(cadence, moment)
        if due is None:
            return {
                "error": "invalid_when",
                "hint": "Use 'YYYY-MM-DD HH:MM' in the user's local time.",
            }
        if due <= moment:
            return {"error": "when_in_past", "hint": "The reminder time must be in the future."}

        if kind_name == "reminder":
            channel = str(channel or "").strip().lower()
            chat_id = str(chat_id or "").strip()
            if not channel or not chat_id:
                resolved = self._resolve_default_target()
                channel = channel or resolved[0]
                chat_id = chat_id or resolved[1]
            if not channel or not chat_id:
                channel = "inbox"
                chat_id = "dashboard"
        else:
            channel = str(channel or "").strip().lower()
            chat_id = str(chat_id or "").strip()

        job = {
            "id": f"job-{secrets.token_hex(6)}",
            "text": text,
            "due_at": due.isoformat(),
            "recurrence": recurrence_norm,
            "channel": channel,
            "chat_id": chat_id,
            "status": "pending",
            "created_at": moment.isoformat(),
            "kind": kind_name,
            "payload": payload if payload is not None else {},
            "timezone_name": str(timezone_name or "").strip(),
            "catch_up": bool(catch_up),
            "grace_minutes": grace,
            "owner": str(owner or ""),
            "last_error": "",
        }

        def _insert():
            self._db.execute(
                """
                INSERT INTO scheduled_jobs (
                    id, text, due_at, recurrence, channel, chat_id, status, created_at,
                    kind, payload, timezone_name, catch_up, grace_minutes, owner, last_error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job["id"],
                    job["text"],
                    job["due_at"],
                    job["recurrence"],
                    job["channel"],
                    job["chat_id"],
                    job["status"],
                    job["created_at"],
                    job["kind"],
                    _dump_payload(job["payload"]),
                    job["timezone_name"],
                    1 if job["catch_up"] else 0,
                    job["grace_minutes"],
                    job["owner"],
                    "",
                ),
            )
            self._db.commit()

        async with self._lock:
            await asyncio.to_thread(_insert)
        logger.info(
            "Scheduler job created: %s kind=%s at %s (%s)",
            job["id"],
            job["kind"],
            job["due_at"],
            job["recurrence"] or "once",
        )
        return job

    async def list_jobs(self, *, kind: str | None = None, **_ignored) -> list[dict]:
        """Pending jobs. ``kind`` restricts the listing (the LLM tool passes 'reminder')."""
        kind_filter = _normalize_kind(kind)

        def _query():
            rows = self._db.execute(
                """
                SELECT id, text, due_at, recurrence, channel, chat_id, status, created_at,
                       kind, payload, timezone_name, catch_up, grace_minutes, owner, last_error
                FROM scheduled_jobs WHERE status = 'pending'
                  AND (? = '' OR kind = ?) ORDER BY due_at ASC LIMIT 50
                """,
                (kind_filter, kind_filter),
            ).fetchall()
            return [self._hydrate(row) for row in rows]

        async with self._lock:
            return await asyncio.to_thread(_query)

    async def get_job(self, job_id: str = "", **_ignored) -> dict | None:
        job_id = str(job_id or "").strip()
        if not job_id:
            return None

        def _query():
            row = self._db.execute(
                """
                SELECT id, text, due_at, recurrence, channel, chat_id, status, created_at,
                       kind, payload, timezone_name, catch_up, grace_minutes, owner, last_error,
                       fired_at
                FROM scheduled_jobs WHERE id = ?
                """,
                (job_id,),
            ).fetchone()
            return self._hydrate(row) if row is not None else None

        async with self._lock:
            return await asyncio.to_thread(_query)

    async def cancel_job(self, job_id: str = "", *, kind: str | None = None, **_ignored) -> dict:
        """Cancel a pending job. ``kind`` restricts it (the LLM tool passes 'reminder')."""
        job_id = str(job_id or "").strip()
        if not job_id:
            return {"error": "job_id_required"}
        kind_filter = _normalize_kind(kind)

        def _cancel():
            cursor = self._db.execute(
                "UPDATE scheduled_jobs SET status = 'cancelled' "
                "WHERE id = ? AND status = 'pending' AND (? = '' OR kind = ?)",
                (job_id, kind_filter, kind_filter),
            )
            self._db.commit()
            return cursor.rowcount

        async with self._lock:
            updated = await asyncio.to_thread(_cancel)
        if not updated:
            return {"error": "not_found", "job_id": job_id}
        return {"status": "cancelled", "job_id": job_id}

    def _resolve_handler(self, kind: str):
        found = self.handlers.resolve(kind)
        if found is not None:
            return found
        context = self.context
        for attr in ("schedule_handlers", "_schedule_handlers"):
            registry = getattr(context, attr, None)
            resolve = getattr(registry, "resolve", None)
            if callable(resolve):
                found = resolve(kind)
                if found is not None:
                    return found
        brain = getattr(context, "brain", None)
        shared = getattr(brain, "schedule_handlers", None) if brain is not None else None
        resolve = getattr(shared, "resolve", None)
        if callable(resolve):
            return resolve(kind)
        return None

    def _beyond_grace(self, job: dict, due: datetime, moment: datetime) -> bool:
        # Un recordatorio atrasado se entrega igual: es lo que el scheduler
        # hacía antes de este enchufe. La gracia y el catch-up valen para el resto.
        if job.get("kind") == "reminder":
            return False
        grace = timedelta(minutes=int(job.get("grace_minutes") or 0))
        if moment <= due + grace:
            return False
        return not bool(job.get("catch_up"))

    async def fire_due_jobs(self, now: datetime | str | None = None) -> int:
        """Entrega lo vencido. Devuelve cuántos trabajos se despacharon de verdad."""

        def _pending():
            rows = self._db.execute(
                """
                SELECT id, text, due_at, recurrence, channel, chat_id, status, created_at,
                       kind, payload, timezone_name, catch_up, grace_minutes, owner, last_error
                FROM scheduled_jobs WHERE status = 'pending' ORDER BY due_at ASC
                """
            ).fetchall()
            return [self._hydrate(row) for row in rows]

        async with self._lock:
            pending = await asyncio.to_thread(_pending)

        reference = self._coerce_now(now, self._tz())
        if reference is not None:
            await self._reap_stale_claims(reference)

        fired = 0
        for job in pending:
            tz = self._job_tz(job)
            moment = self._coerce_now(now, tz)
            if moment is None:
                continue
            due = self._parse_when(job["due_at"], tz)
            if due is None or due > moment:
                continue
            handler = None
            if job["kind"] != "reminder":
                handler = self._resolve_handler(job["kind"])
                if handler is None:
                    # The owning module may not be loaded yet: keep it pending
                    # and retry on the next sweep.
                    await self._note_no_handler(job)
                    continue
            if self._beyond_grace(job, due, moment):
                await self._skip_missed(job, due, moment)
                continue
            if not await self._claim(job, "claimed", moment):
                continue
            key = (job["id"], job["due_at"])
            self._inflight.add(key)
            finished = False
            try:
                if job["kind"] == "reminder":
                    delivered = await self._deliver_reminder(job)
                    if delivered is None:
                        continue
                    await self._complete(job, due, moment, delivered_via=delivered)
                    finished = True
                else:
                    try:
                        outcome = handler(job)
                        if inspect.isawaitable(outcome):
                            await outcome
                    except Exception as exc:
                        logger.warning("Scheduler handler failed for %s: %s", job["id"], exc)
                        final = "pending" if job.get("recurrence") else "failed"
                        await self._fail(job, str(exc), moment, final_status=final, advance=bool(job.get("recurrence")))
                        finished = True
                        continue
                    await self._complete(job, due, moment, delivered_via=job["kind"])
                    finished = True
                fired += 1
            finally:
                self._inflight.discard(key)
                if not finished:
                    # Delivery failed, or the loop was cancelled mid-flight:
                    # free the claim so the next sweep retries this instant.
                    self._release_claim_now(job)
        return fired

    async def _note_no_handler(self, job: dict) -> None:
        if job.get("last_error") == "kind_desconocido":
            return

        def _mark():
            self._db.execute(
                "UPDATE scheduled_jobs SET last_error = 'kind_desconocido' WHERE id = ? AND status = 'pending'",
                (job["id"],),
            )
            self._db.commit()

        async with self._lock:
            await asyncio.to_thread(_mark)

    def _release_claim_now(self, job: dict) -> None:
        """Synchronous release: safe to call while a cancellation is propagating."""
        try:
            self._db.execute(
                "DELETE FROM executions WHERE job_id = ? AND scheduled_instant = ? AND status = 'claimed'",
                (job["id"], job["due_at"]),
            )
            self._db.commit()
        except Exception:
            logger.exception("Could not release claim for %s", job["id"])

    async def _reap_stale_claims(self, reference: datetime) -> None:
        """Drop 'claimed' rows left by a worker that died before finishing."""

        def _reap():
            rows = self._db.execute(
                "SELECT id, job_id, scheduled_instant, claimed_at FROM executions WHERE status = 'claimed'"
            ).fetchall()
            stale = []
            for row in rows:
                if (row["job_id"], row["scheduled_instant"]) in self._inflight:
                    continue
                claimed = parse_local_when(row["claimed_at"], reference.tzinfo)
                if claimed is None or reference - claimed >= timedelta(seconds=STALE_CLAIM_SECONDS):
                    stale.append(row["id"])
            for row_id in stale:
                self._db.execute("DELETE FROM executions WHERE id = ?", (row_id,))
            if stale:
                self._db.commit()
            return len(stale)

        async with self._lock:
            reaped = await asyncio.to_thread(_reap)
        if reaped:
            logger.warning("Scheduler released %d stale claim(s)", reaped)

    async def _claim(self, job: dict, status: str, moment: datetime) -> bool:
        def _insert():
            try:
                self._db.execute(
                    """
                    INSERT INTO executions (job_id, scheduled_instant, status, claimed_at, error)
                    VALUES (?, ?, ?, ?, '')
                    """,
                    (job["id"], job["due_at"], status, moment.isoformat()),
                )
                self._db.commit()
                return True
            except sqlite3.IntegrityError:
                return False

        async with self._lock:
            return await asyncio.to_thread(_insert)

    async def _release_claim(self, job: dict) -> None:
        def _delete():
            self._db.execute(
                "DELETE FROM executions WHERE job_id = ? AND scheduled_instant = ?",
                (job["id"], job["due_at"]),
            )
            self._db.commit()

        async with self._lock:
            await asyncio.to_thread(_delete)

    async def _mark_execution(self, job: dict, status: str, error: str = "") -> None:
        def _update():
            self._db.execute(
                """
                UPDATE executions SET status = ?, error = ?
                WHERE job_id = ? AND scheduled_instant = ?
                """,
                (status, error, job["id"], job["due_at"]),
            )
            self._db.commit()

        async with self._lock:
            await asyncio.to_thread(_update)

    async def _deliver_reminder(self, job: dict) -> str | None:
        """None significa 'no se pudo, hay que reintentar'. Si no, el canal real."""
        tool = f"message.send_{job['channel']}"
        message = f"🔔 Recordatorio: {job['text']}"
        connectors = self.context.connectors
        has_channel_tool = (
            job["channel"] != "inbox"
            and connectors is not None
            and connectors.has_tool(tool)
        )
        if has_channel_tool:
            try:
                await connectors.execute_tool(tool, {"chat_id": job["chat_id"], "text": message})
            except Exception as exc:
                logger.warning("Scheduler delivery failed for %s via %s: %s", job["id"], tool, exc)
                return None
            return job["channel"]
        try:
            await self.context.broadcast_event(
                "scheduler_reminder",
                {"job_id": job["id"], "text": job["text"], "delivered_via": "inbox"},
            )
        except Exception as exc:
            logger.warning("Scheduler inbox delivery failed for %s: %s", job["id"], exc)
            return None
        return "inbox"

    async def _complete(self, job: dict, due: datetime, moment: datetime, *, delivered_via: str) -> None:
        nxt = self._next_due(job, due, moment)
        await self._mark_execution(job, "done")

        def _mark():
            metadata = json.dumps({"delivered_via": delivered_via})
            if nxt is not None:
                self._db.execute(
                    """
                    UPDATE scheduled_jobs
                    SET due_at = ?, fired_at = ?, metadata = ?, last_error = ''
                    WHERE id = ?
                    """,
                    (nxt.isoformat(), moment.isoformat(), metadata, job["id"]),
                )
            else:
                self._db.execute(
                    """
                    UPDATE scheduled_jobs
                    SET status = 'done', fired_at = ?, metadata = ?, last_error = ''
                    WHERE id = ?
                    """,
                    (moment.isoformat(), metadata, job["id"]),
                )
            self._db.commit()

        async with self._lock:
            await asyncio.to_thread(_mark)
        logger.info("Scheduler job fired: %s via %s", job["id"], delivered_via)

    async def _skip_missed(self, job: dict, due: datetime, moment: datetime) -> None:
        if not await self._claim(job, "missed", moment):
            return
        nxt = self._next_due(job, due, moment)

        def _mark():
            if nxt is not None:
                self._db.execute(
                    """
                    UPDATE scheduled_jobs
                    SET due_at = ?, last_error = 'missed'
                    WHERE id = ?
                    """,
                    (nxt.isoformat(), job["id"]),
                )
            else:
                self._db.execute(
                    """
                    UPDATE scheduled_jobs
                    SET status = 'missed', last_error = 'missed', fired_at = ?
                    WHERE id = ?
                    """,
                    (moment.isoformat(), job["id"]),
                )
            self._db.commit()

        async with self._lock:
            await asyncio.to_thread(_mark)
        logger.info("Scheduler job missed (outside grace, catch_up off): %s", job["id"])

    async def _fail(self, job: dict, error: str, moment: datetime, *, final_status: str, advance: bool = False) -> None:
        await self._mark_execution(job, "failed", error)
        nxt = self._next_due(job, self._parse_when(job["due_at"], self._job_tz(job)) or moment, moment) if advance else None

        def _mark():
            if advance and nxt is not None:
                self._db.execute(
                    """
                    UPDATE scheduled_jobs
                    SET due_at = ?, last_error = ?, status = 'pending'
                    WHERE id = ?
                    """,
                    (nxt.isoformat(), error, job["id"]),
                )
            else:
                self._db.execute(
                    """
                    UPDATE scheduled_jobs
                    SET status = ?, last_error = ?, fired_at = ?
                    WHERE id = ?
                    """,
                    (final_status, error, moment.isoformat(), job["id"]),
                )
            self._db.commit()

        async with self._lock:
            await asyncio.to_thread(_mark)

    def _next_due(self, job: dict, due: datetime, moment: datetime) -> datetime | None:
        cadence = parse_cadence(job.get("recurrence") or "")
        if cadence is None:
            return None
        return advance(cadence, due, moment)

    @staticmethod
    def _valid_recurrence(recurrence: str) -> bool:
        return parse_cadence(recurrence) is not None

    def _next_occurrence(self, job: dict) -> datetime | None:
        due = self._parse_when(job.get("due_at") or "", self._job_tz(job)) or self._now()
        return self._next_due(job, due, self._now())

    def _resolve_default_target(self) -> tuple[str, str]:
        """Fall back to module settings, then to the most recent chat of any
        active communication channel (single-user instances)."""
        channel = str(self.context.resolve_setting("default_channel") or "").strip().lower()
        chat_id = str(self.context.resolve_setting("default_chat_id") or "").strip()
        if channel and chat_id:
            return channel, chat_id
        runtime_root = Path(self.context.runtime_dir).parent
        for candidate in KNOWN_CHANNELS:
            for module_dir in (f"x-lumen-comunicacion-{candidate}", candidate):
                state_path = runtime_root / module_dir / "runtime.json"
                if not state_path.exists():
                    continue
                try:
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    continue
                last_chat = str(state.get("last_chat_id") or "").strip()
                if last_chat:
                    return channel or candidate, chat_id or last_chat
        return channel, chat_id

    async def start(self):
        self._loop_task = asyncio.create_task(self._sweep_loop())

    async def _sweep_loop(self):
        while True:
            try:
                await self.fire_due_jobs()
            except Exception:
                logger.exception("Scheduler sweep failed; retrying next interval")
            await asyncio.sleep(SWEEP_INTERVAL_SECONDS)


SchedulerRuntime = ExtensibleScheduler


async def activate(context):
    runtime = SchedulerRuntime(context)
    await runtime.init_store()

    # The LLM-facing tools are narrow wrappers: they pin kind='reminder' and
    # drop every argument outside the schema. The full create/list/cancel API
    # stays on the runtime object for other modules.
    async def create_reminder(
        text: str = "",
        when: str = "",
        recurrence: str = "",
        channel: str = "",
        chat_id: str = "",
        **_ignored,
    ) -> dict:
        return await runtime.create_job(
            text=text,
            when=when,
            recurrence=recurrence,
            channel=channel,
            chat_id=chat_id,
            kind="reminder",
        )

    async def list_reminders(**_ignored) -> list[dict]:
        return await runtime.list_jobs(kind="reminder")

    async def cancel_reminder(job_id: str = "", **_ignored) -> dict:
        return await runtime.cancel_job(job_id=job_id, kind="reminder")

    context.register_tool(
        "scheduler__create",
        "Schedule a reminder for the user. The message is delivered automatically "
        "at the given time through the conversation channel. Use for any request "
        "like 'remind me to X at Y' or recurring reminders.",
        {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "What to remind, in the user's words."},
                "when": {
                    "type": "string",
                    "description": "Local date-time 'YYYY-MM-DD HH:MM'. Resolve relative times ('in 2 hours', 'tomorrow 10am') to absolute before calling.",
                },
                "recurrence": {
                    "type": "string",
                    "description": "Optional: 'daily' or 'weekly:mon'..'weekly:sun' for recurring reminders.",
                },
                "channel": {"type": "string", "description": "Optional delivery channel (whatsapp, telegram...). Defaults to the active conversation channel."},
                "chat_id": {"type": "string", "description": "Optional chat id. Defaults to the active conversation."},
            },
            "required": ["text", "when"],
        },
        create_reminder,
        metadata={"kind": "module", "module": MODULE_NAME},
    )
    context.register_tool(
        "scheduler__list",
        "List the user's pending scheduled reminders.",
        {"type": "object", "properties": {}},
        list_reminders,
        metadata={"kind": "module", "module": MODULE_NAME},
    )
    context.register_tool(
        "scheduler__cancel",
        "Cancel a scheduled reminder by its job id (see scheduler__list).",
        {
            "type": "object",
            "properties": {"job_id": {"type": "string", "description": "Job id to cancel."}},
            "required": ["job_id"],
        },
        cancel_reminder,
        metadata={"kind": "module", "module": MODULE_NAME},
    )

    await runtime.start()
    return runtime


async def deactivate(context, runtime):
    if runtime is not None:
        await runtime.close()

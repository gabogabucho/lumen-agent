"""E7: extensible jobs on the existing reminder scheduler."""

import asyncio
import inspect
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from lumen.core.module_runtime import ModuleRuntimeContext
from lumen.core.schedule import (
    ExtensibleScheduler,
    ScheduleHandlerRegistry,
    advance,
    initial_due,
    parse_cadence,
)

ART = ZoneInfo("America/Argentina/Buenos_Aires")
UTC = ZoneInfo("UTC")
FRIDAY = datetime(2026, 11, 27, 15, 0, tzinfo=ART)
MONDAY_NINE = datetime(2026, 11, 30, 9, 0, tzinfo=ART)


class Ctx:
    def __init__(self, runtime_dir: Path, timezone_name="UTC", brain=None):
        self.name = "scheduler"
        self.runtime_dir = runtime_dir
        self.module_dir = runtime_dir
        self.manifest = {}
        self.config = {"locale": {"timezone": timezone_name}}
        self.connectors = None
        self.brain = brain
        self.broadcasts = []
        self.registered = {}

    def ensure_runtime_dir(self):
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        return self.runtime_dir

    def resolve_setting(self, key, env_name=None):
        return None

    def register_tool(self, name, description, parameters, handler, metadata=None):
        self.registered[name] = {"parameters": parameters, "handler": handler}

    async def broadcast_event(self, event_type, payload):
        self.broadcasts.append({"type": event_type, "payload": payload})
        return 1


def _rows(db_path: Path):
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    rows = [dict(row) for row in connection.execute("SELECT * FROM executions ORDER BY id")]
    connection.close()
    return rows


async def _runtime(tmp_path: Path, **config):
    ctx = Ctx(tmp_path, **config)
    runtime = ExtensibleScheduler(ctx)
    await runtime.init_store()
    return ctx, runtime


def test_create_job_extensions_are_keyword_only():
    signature = inspect.signature(ExtensibleScheduler.create_job)
    for name in ("kind", "payload", "timezone_name", "catch_up", "grace_minutes", "owner", "now"):
        assert signature.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["kind"].default == "reminder"
    assert signature.parameters["catch_up"].default is False
    assert signature.parameters["grace_minutes"].default == 15


def test_cadences_from_friday():
    now = datetime(2026, 11, 27, 10, 0, tzinfo=ART)
    assert initial_due(parse_cadence("30m"), now) == datetime(2026, 11, 27, 10, 30, tzinfo=ART)
    assert initial_due(parse_cadence("2h"), now) == datetime(2026, 11, 27, 12, 0, tzinfo=ART)
    assert initial_due(parse_cadence("1d"), now) == datetime(2026, 11, 28, 10, 0, tzinfo=ART)
    assert initial_due(parse_cadence("every 2h"), now) == datetime(2026, 11, 27, 12, 0, tzinfo=ART)
    assert initial_due(parse_cadence("every monday 9am"), FRIDAY) == MONDAY_NINE
    assert initial_due(parse_cadence("0 9 * * 1"), now) == MONDAY_NINE
    sunday = datetime(2026, 11, 29, 9, 0, tzinfo=ART)
    assert initial_due(parse_cadence("0 9 * * 0"), now) == sunday
    assert initial_due(parse_cadence("0 9 * * 7"), now) == sunday
    # Day-of-month and day-of-week both set: Vixie OR, so Monday wins over the 1st.
    assert initial_due(parse_cadence("0 9 1 * 1"), now) == MONDAY_NINE
    assert parse_cadence("daily").kind == "daily"
    assert parse_cadence("weekly:mon").weekday == 0
    assert parse_cadence("hourly") is None


async def test_job_timezone_wins_over_context_locale(tmp_path):
    ctx, runtime = await _runtime(tmp_path, timezone_name="UTC")
    seen = []

    async def handler(job):
        seen.append(job["due_at"])

    runtime.register_schedule_handler("digest", handler)
    created = await runtime.create_job(
        text="lunes",
        recurrence="every monday 9am",
        kind="digest",
        payload={"board": "ops"},
        timezone_name="America/Argentina/Buenos_Aires",
        now=datetime(2026, 11, 27, 18, 0, tzinfo=UTC),
    )
    assert datetime.fromisoformat(created["due_at"]) == MONDAY_NINE
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 30, 11, 59, tzinfo=UTC)) == 0
    assert seen == []
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 30, 12, 0, tzinfo=UTC)) == 1
    assert seen == [created["due_at"]]
    stored = await runtime.get_job(created["id"])
    assert stored["payload"] == {"board": "ops"}
    assert stored["timezone_name"] == "America/Argentina/Buenos_Aires"
    await runtime.close()


async def test_create_persists_cadence_and_rejects_bad_input(tmp_path):
    ctx, runtime = await _runtime(tmp_path)
    now = datetime(2026, 11, 27, 8, 0, tzinfo=ART)
    once = await runtime.create_job(
        text="una vez",
        when="2026-11-30 09:00",
        kind="digest",
        payload={"n": 1},
        timezone_name="America/Argentina/Buenos_Aires",
        now=now,
    )
    assert once["recurrence"] == ""
    daily = await runtime.create_job(
        text="cada dia",
        when="2026-11-28 09:00",
        recurrence="daily",
        kind="digest",
        payload={},
        timezone_name="America/Argentina/Buenos_Aires",
        now=now,
    )
    weekly = await runtime.create_job(
        text="lunes",
        when="2026-11-30 09:00",
        recurrence="weekly:mon",
        kind="digest",
        payload={},
        timezone_name="America/Argentina/Buenos_Aires",
        now=now,
    )
    interval = await runtime.create_job(
        text="media hora",
        recurrence="30m",
        kind="digest",
        payload={"ok": True},
        timezone_name="America/Argentina/Buenos_Aires",
        now=FRIDAY,
    )
    assert datetime.fromisoformat(interval["due_at"]) == datetime(2026, 11, 27, 15, 30, tzinfo=ART)
    past = await runtime.create_job(
        text="ayer",
        when="2026-11-20 09:00",
        kind="digest",
        payload={},
        timezone_name="America/Argentina/Buenos_Aires",
        now=now,
    )
    assert past["error"] == "when_in_past"
    bad_zone = await runtime.create_job(
        text="zona",
        when="2026-11-30 09:00",
        kind="digest",
        payload={},
        timezone_name="Not/AZone",
        now=now,
    )
    assert bad_zone["error"] == "invalid_timezone"
    empty = await runtime.create_job(kind="digest", when="2026-11-30 09:00", now=now)
    assert empty["error"] == "text_required"
    with pytest.raises(TypeError):
        await runtime.create_job("t", "2026-11-30 09:00", "", "", "", "digest")

    await runtime.close()
    restarted = ExtensibleScheduler(ctx)
    await restarted.init_store()
    pending = await restarted.list_jobs()
    by_text = {job["text"]: job for job in pending}
    assert by_text["una vez"]["kind"] == "digest"
    assert by_text["una vez"]["payload"] == {"n": 1}
    assert by_text["cada dia"]["recurrence"] == "daily"
    assert by_text["lunes"]["recurrence"] == "weekly:mon"
    nxt = advance(parse_cadence("weekly:mon"), datetime.fromisoformat(weekly["due_at"]), MONDAY_NINE)
    assert nxt == datetime(2026, 12, 7, 9, 0, tzinfo=ART)
    await restarted.close()


async def test_grace_catchup_and_missed_slot(tmp_path):
    calls = []

    async def handler(job):
        calls.append(job["id"])

    anchor = datetime(2026, 11, 27, 12, 0, tzinfo=ART)
    ctx, runtime = await _runtime(tmp_path / "grace")
    runtime.register_schedule_handler("digest", handler)
    inside = await runtime.create_job(
        text="dentro",
        when="2026-11-27 12:05",
        kind="digest",
        payload={"n": 1},
        timezone_name="America/Argentina/Buenos_Aires",
        catch_up=False,
        grace_minutes=15,
        now=anchor,
    )
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 27, 12, 20, tzinfo=ART)) == 1
    assert calls == [inside["id"]]

    missed = await runtime.create_job(
        text="perdido",
        when="2026-11-27 12:05",
        kind="digest",
        payload={"n": 1},
        timezone_name="America/Argentina/Buenos_Aires",
        catch_up=False,
        grace_minutes=15,
        now=anchor,
    )
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 27, 12, 21, tzinfo=ART)) == 0
    assert calls == [inside["id"]]
    stored = await runtime.get_job(missed["id"])
    assert stored["status"] == "missed"
    assert stored["last_error"] == "missed"
    rows = _rows(runtime.db_path)
    assert [row for row in rows if row["job_id"] == missed["id"]][0]["status"] == "missed"

    caught = await runtime.create_job(
        text="atrasado",
        when="2026-11-20 09:00",
        recurrence="1d",
        kind="digest",
        payload={"n": 2},
        timezone_name="America/Argentina/Buenos_Aires",
        catch_up=True,
        grace_minutes=15,
        now=datetime(2026, 11, 20, 8, 0, tzinfo=ART),
    )
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 27, 10, 0, tzinfo=ART)) == 1
    assert caught["id"] in calls
    jumped = await runtime.get_job(caught["id"])
    assert jumped["status"] == "pending"
    assert datetime.fromisoformat(jumped["due_at"]) == datetime(2026, 11, 28, 9, 0, tzinfo=ART)

    skipped = await runtime.create_job(
        text="salto",
        when="2026-11-20 09:00",
        recurrence="daily",
        kind="digest",
        payload={"n": 3},
        timezone_name="America/Argentina/Buenos_Aires",
        catch_up=False,
        grace_minutes=15,
        now=datetime(2026, 11, 20, 8, 0, tzinfo=ART),
    )
    before = len(calls)
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 27, 10, 0, tzinfo=ART)) == 0
    assert len(calls) == before
    skipped_job = await runtime.get_job(skipped["id"])
    assert skipped_job["status"] == "pending"
    assert skipped_job["last_error"] == "missed"
    assert datetime.fromisoformat(skipped_job["due_at"]) == datetime(2026, 11, 28, 9, 0, tzinfo=ART)
    missed_rows = [row for row in _rows(runtime.db_path) if row["job_id"] == skipped["id"]]
    assert len(missed_rows) == 1
    assert missed_rows[0]["scheduled_instant"] == skipped["due_at"]
    await runtime.close()


async def test_unknown_kind_is_kept_and_claim_is_idempotent(tmp_path):
    ctx, runtime = await _runtime(tmp_path)
    created = await runtime.create_job(
        text="huérfano",
        when="2026-11-30 09:00",
        kind="no-such",
        payload={"a": 1},
        timezone_name="America/Argentina/Buenos_Aires",
        now=datetime(2026, 11, 27, 9, 0, tzinfo=ART),
    )
    assert await runtime.fire_due_jobs(now=MONDAY_NINE) == 0
    stored = await runtime.get_job(created["id"])
    assert stored is not None
    assert stored["status"] == "pending"
    assert stored["last_error"] == "kind_desconocido"
    assert [job["id"] for job in await runtime.list_jobs()] == [created["id"]]
    assert _rows(runtime.db_path) == []

    calls = []
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def handler(job):
        connection = sqlite3.connect(runtime.db_path)
        status = connection.execute(
            "SELECT status FROM executions WHERE job_id = ? AND scheduled_instant = ?",
            (job["id"], job["due_at"]),
        ).fetchone()[0]
        connection.close()
        calls.append(status)
        entered.set()
        await gate.wait()

    runtime.register_schedule_handler("digest", handler)
    job = await runtime.create_job(
        text="una",
        when="2026-11-30 09:00",
        kind="digest",
        payload={"a": 1},
        timezone_name="America/Argentina/Buenos_Aires",
        now=datetime(2026, 11, 27, 9, 0, tzinfo=ART),
    )
    first = asyncio.create_task(runtime.fire_due_jobs(now=MONDAY_NINE))
    await entered.wait()
    second = asyncio.create_task(runtime.fire_due_jobs(now=MONDAY_NINE))
    await asyncio.sleep(0.05)
    gate.set()
    assert await first == 1
    assert await second == 0
    assert calls == ["claimed"]
    again = await runtime.fire_due_jobs(now=MONDAY_NINE)
    assert again == 0
    assert calls == ["claimed"]
    done = _rows(runtime.db_path)
    digest_rows = [row for row in done if row["job_id"] == job["id"]]
    assert len(digest_rows) == 1
    assert digest_rows[0]["status"] == "done"

    claimed = await runtime._claim(await runtime.get_job(job["id"]), "claimed", MONDAY_NINE)
    assert claimed is False
    await runtime.close()


async def test_handler_errors_and_late_reminders(tmp_path):
    ctx, runtime = await _runtime(tmp_path)

    async def boom(job):
        raise RuntimeError("handler-roto")

    runtime.register_schedule_handler("digest", boom)
    now = datetime(2026, 11, 27, 8, 0, tzinfo=ART)
    once = await runtime.create_job(
        text="falla",
        when="2026-11-27 09:00",
        kind="digest",
        payload={"a": 1},
        timezone_name="America/Argentina/Buenos_Aires",
        now=now,
    )
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 27, 9, 0, tzinfo=ART)) == 0
    failed = await runtime.get_job(once["id"])
    assert failed["status"] == "failed"
    assert "handler-roto" in failed["last_error"]

    recurring = await runtime.create_job(
        text="sigue",
        when="2026-11-27 09:00",
        recurrence="1d",
        kind="digest",
        payload={"a": 1},
        timezone_name="America/Argentina/Buenos_Aires",
        now=now,
    )
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 27, 9, 0, tzinfo=ART)) == 0
    kept = await runtime.get_job(recurring["id"])
    assert kept["status"] == "pending"
    assert "handler-roto" in kept["last_error"]
    assert datetime.fromisoformat(kept["due_at"]) == datetime(2026, 11, 28, 9, 0, tzinfo=ART)

    reminder = await runtime.create_job(
        text="tarde",
        when="2026-11-27 09:00",
        channel="inbox",
        chat_id="dashboard",
        catch_up=False,
        grace_minutes=0,
        now=now,
        timezone_name="America/Argentina/Buenos_Aires",
    )
    assert reminder["kind"] == "reminder"
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 27, 12, 0, tzinfo=ART)) == 1
    assert ctx.broadcasts[0]["payload"] == {
        "job_id": reminder["id"],
        "text": "tarde",
        "delivered_via": "inbox",
    }
    assert await runtime.list_jobs() == [] or all(
        job["id"] != reminder["id"] for job in await runtime.list_jobs()
    )
    await runtime.close()


async def test_register_unregister_is_shared_and_reminder_is_reserved(tmp_path):
    from lumen.core.brain import Brain
    from lumen.core.catalog import Catalog
    from lumen.core.connectors import ConnectorRegistry
    from lumen.core.consciousness import Consciousness
    from lumen.core.memory import Memory
    from lumen.core.personality import Personality
    from unittest.mock import MagicMock
    import yaml

    (tmp_path / "c.yaml").write_text(
        yaml.dump({"identity": {"name": "TestLumen"}, "nature": ["modular"]}),
        encoding="utf-8",
    )
    consciousness = Consciousness(config_path=tmp_path / "c.yaml")
    (tmp_path / "p.yaml").write_text(
        yaml.dump({"identity": {"name": "Host", "role": "Host"}}),
        encoding="utf-8",
    )
    (tmp_path / "index.yaml").write_text(yaml.dump({"modules": []}), encoding="utf-8")
    brain = Brain(
        consciousness=consciousness,
        personality=Personality(tmp_path / "p.yaml"),
        memory=MagicMock(spec=Memory),
        connectors=ConnectorRegistry(),
        registry=__import__("lumen.core.registry", fromlist=["Registry"]).Registry(),
        catalog=Catalog(tmp_path / "index.yaml"),
        model="test-model",
        llm_client=MagicMock(),
    )
    module_a = ModuleRuntimeContext(
        name="a",
        module_dir=tmp_path,
        runtime_dir=tmp_path / "a",
        manifest={},
        config={"locale": {"timezone": "UTC"}},
        brain=brain,
    )
    module_b = ModuleRuntimeContext(
        name="b",
        module_dir=tmp_path,
        runtime_dir=tmp_path / "b",
        manifest={},
        config={"locale": {"timezone": "UTC"}},
        brain=brain,
    )
    seen = []

    async def handler(job):
        seen.append(job["kind"])

    with pytest.raises(ValueError):
        module_a.register_schedule_handler("reminder", handler)
    assert ScheduleHandlerRegistry().resolve("reminder") is None

    unregister = module_a.register_schedule_handler("digest", handler)
    assert module_a.schedule_handlers.resolve("digest") is handler
    assert brain.schedule_handlers.resolve("digest") is handler

    runtime = ExtensibleScheduler(module_b)
    await runtime.init_store()
    created = await runtime.create_job(
        text="compartido",
        when="2026-11-30 09:00",
        kind="digest",
        payload={"ok": True},
        timezone_name="UTC",
        now=datetime(2026, 11, 27, 9, 0, tzinfo=UTC),
    )
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 30, 9, 0, tzinfo=UTC)) == 1
    assert seen == ["digest"]
    unregister()
    assert module_a.schedule_handlers.resolve("digest") is None
    assert brain.schedule_handlers.resolve("digest") is None

    orphan = await runtime.create_job(
        text="sin handler",
        when="2026-11-30 10:00",
        kind="digest",
        payload={"ok": True},
        timezone_name="UTC",
        now=datetime(2026, 11, 27, 9, 0, tzinfo=UTC),
    )
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 30, 10, 0, tzinfo=UTC)) == 0
    assert (await runtime.get_job(orphan["id"]))["last_error"] == "kind_desconocido"
    assert created["id"] != orphan["id"]
    await runtime.close()


async def test_activate_keeps_the_reminder_tool_schema(tmp_path):
    from lumen.core.schedule import activate, deactivate

    ctx = Ctx(tmp_path)
    runtime = await activate(ctx)
    parameters = ctx.registered["scheduler__create"]["parameters"]
    assert parameters["required"] == ["text", "when"]
    assert set(parameters["properties"]) == {"text", "when", "recurrence", "channel", "chat_id"}
    await deactivate(ctx, runtime)


async def _digest_job(runtime, **extra):
    return await runtime.create_job(
        text="d",
        when="2026-11-30 09:00",
        kind="digest",
        payload={"a": 1},
        timezone_name="UTC",
        now=datetime(2026, 11, 27, 9, 0, tzinfo=UTC),
        **extra,
    )


async def test_cancelled_sweep_releases_the_claim(tmp_path):
    ctx, runtime = await _runtime(tmp_path)
    entered = asyncio.Event()

    async def handler(job):
        entered.set()
        await asyncio.Event().wait()

    runtime.register_schedule_handler("digest", handler)
    job = await _digest_job(runtime)
    now = datetime(2026, 11, 30, 9, 0, tzinfo=UTC)
    task = asyncio.create_task(runtime.fire_due_jobs(now=now))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _rows(runtime.db_path) == []

    seen = []

    async def ok(job):
        seen.append(job["id"])

    runtime.register_schedule_handler("digest", ok)
    assert await runtime.fire_due_jobs(now=now) == 1
    assert seen == [job["id"]]
    await runtime.close()


async def test_stale_claims_from_a_dead_worker_are_reaped(tmp_path):
    ctx, runtime = await _runtime(tmp_path)
    seen = []

    async def handler(job):
        seen.append(job["id"])

    runtime.register_schedule_handler("digest", handler)
    job = await _digest_job(runtime)
    due = datetime(2026, 11, 30, 9, 0, tzinfo=UTC)
    # A previous process claimed the instant and died.
    assert await runtime._claim(await runtime.get_job(job["id"]), "claimed", due)
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 30, 9, 5, tzinfo=UTC)) == 0
    assert seen == []
    assert await runtime.fire_due_jobs(now=datetime(2026, 11, 30, 9, 11, tzinfo=UTC)) == 1
    assert seen == [job["id"]]
    await runtime.close()


async def test_missing_handler_keeps_job_pending_until_registered(tmp_path):
    ctx, runtime = await _runtime(tmp_path)
    job = await _digest_job(runtime, recurrence="daily")
    now = datetime(2026, 11, 30, 9, 0, tzinfo=UTC)
    assert await runtime.fire_due_jobs(now=now) == 0
    assert (await runtime.get_job(job["id"]))["status"] == "pending"
    seen = []

    async def handler(item):
        seen.append(item["id"])

    runtime.register_schedule_handler("digest", handler)
    assert await runtime.fire_due_jobs(now=now) == 1
    assert seen == [job["id"]]
    await runtime.close()


async def test_llm_tools_are_pinned_to_reminders(tmp_path):
    from lumen.core.schedule import activate, deactivate

    ctx = Ctx(tmp_path)
    runtime = await activate(ctx)
    create = ctx.registered["scheduler__create"]["handler"]
    made = await create(
        text="x",
        when="2099-01-01 10:00",
        kind="digest",
        payload={"evil": True},
        owner="root",
        catch_up=True,
        now="2000-01-01 00:00",
    )
    assert made["kind"] == "reminder"
    assert made["owner"] == ""
    assert made["catch_up"] is False
    assert made["payload"] == {}
    assert made["due_at"].startswith("2099")

    hidden = await runtime.create_job(
        text="secret", when="2099-01-01 11:00", kind="digest", payload={"k": 1}, owner="mod", timezone_name="UTC"
    )
    listed = await ctx.registered["scheduler__list"]["handler"]()
    assert [item["id"] for item in listed] == [made["id"]]
    cancelled = await ctx.registered["scheduler__cancel"]["handler"](job_id=hidden["id"])
    assert cancelled["error"] == "not_found"
    assert (await runtime.get_job(hidden["id"]))["status"] == "pending"
    assert (await runtime.cancel_job(job_id=hidden["id"]))["status"] == "cancelled"
    await deactivate(ctx, runtime)


async def test_duplicate_kind_from_another_module_is_rejected_and_unload_unregisters(tmp_path):
    from lumen.core.schedule import ScheduleHandlerRegistry

    shared = ScheduleHandlerRegistry()

    class FakeBrain:
        schedule_handlers = shared

    def make(name):
        return ModuleRuntimeContext(
            name=name,
            module_dir=tmp_path,
            runtime_dir=tmp_path / name,
            manifest={},
            config={},
            brain=FakeBrain(),
        )

    a, b = make("a"), make("b")

    async def first(job):
        return None

    async def second(job):
        return None

    a.register_schedule_handler("digest", first)
    with pytest.raises(ValueError):
        b.register_schedule_handler("digest", second)
    assert shared.resolve("digest") is first
    a.unregister_registered_tools()
    assert shared.resolve("digest") is None
    b.register_schedule_handler("digest", second)
    assert shared.resolve("digest") is second

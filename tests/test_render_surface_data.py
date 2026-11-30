"""E8: push data to an open surface without an LLM turn."""

import asyncio
import inspect

import pytest

from lumen.core.brain import Brain
from lumen.core.module_runtime import ModuleRuntimeContext
from lumen.core.registry import Capability, CapabilityKind, CapabilityStatus, Registry
from lumen.core.surfaces import RenderResult, render_surface_data


SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}},
    "required": ["title"],
    "additionalProperties": False,
}


def _registry():
    registry = Registry()
    registry.register(
        Capability(
            kind=CapabilityKind.SURFACE,
            name="notification",
            description="A card",
            status=CapabilityStatus.READY,
            metadata={"schema": SCHEMA},
        )
    )
    registry.register(
        Capability(
            kind=CapabilityKind.SURFACE,
            name="pending",
            description="No shell yet",
            status=CapabilityStatus.NO_RENDERER,
            metadata={"schema": SCHEMA},
        )
    )
    registry.register(
        Capability(
            kind=CapabilityKind.SURFACE,
            name="broken",
            description="Bad schema",
            status=CapabilityStatus.READY,
            metadata={"schema": {"type": "not-a-json-schema-type"}},
        )
    )
    return registry


class Host:
    def __init__(self, renderer=None, registry=None):
        self.registry = registry if registry is not None else _registry()
        self._surface_renderer = renderer
        self.complete_calls = 0

    async def complete(self, **kwargs):
        self.complete_calls += 1
        raise AssertionError("render_surface_data must not call the LLM")


def test_signatures():
    public = inspect.signature(render_surface_data)
    assert list(public.parameters) == ["brain", "surface", "data", "id"]
    brain = inspect.signature(Brain.render_surface_data)
    assert [name for name in brain.parameters if name != "self"] == ["surface", "data", "id"]
    context = inspect.signature(ModuleRuntimeContext.render_surface_data)
    assert [name for name in context.parameters if name != "self"] == ["surface", "data", "id"]


async def test_rejects_unknown_not_ready_invalid_and_missing_renderer():
    calls = []

    async def renderer(surface, data, surface_id):
        calls.append((surface, data, surface_id))
        return {"ok": True}

    host = Host(renderer)
    unknown = await render_surface_data(host, "missing", {"title": "hola"}, id="panel")
    assert unknown.reason == "surface_unavailable"
    assert unknown.rendered is False
    pending = await render_surface_data(host, "pending", {"title": "hola"})
    assert pending.reason == "surface_unavailable"
    invalid = await render_surface_data(host, "notification", {"nope": 1}, id="panel")
    assert invalid.reason == "invalid_data"
    assert invalid.rendered is False
    assert invalid.id == "panel"
    not_object = await render_surface_data(host, "notification", "hola")
    assert not_object.reason == "invalid_data"
    broken = await render_surface_data(host, "broken", {"title": "hola"})
    assert broken.reason == "invalid_data"
    assert calls == []

    bare = Host(renderer=None)
    missing = await render_surface_data(bare, "notification", {"title": "hola"}, id="panel")
    assert missing.reason == "surface_unavailable"
    assert missing.rendered is False
    assert missing.id == "panel"
    assert host.complete_calls == 0


async def test_valid_push_updates_in_place_and_reports_delivery():
    seen = []

    async def renderer(surface, data, surface_id):
        seen.append((surface, dict(data), surface_id))
        if data["title"] == "no":
            return {"ok": False}
        return {"ok": True, "id": surface_id}

    host = Host(renderer)
    first = await render_surface_data(host, "notification", {"title": "hola"}, id="panel-1")
    second = await render_surface_data(host, "notification", {"title": "chau"}, id="panel-1")
    failed = await render_surface_data(host, "notification", {"title": "no"}, id="panel-1")
    assert first.ok is True and first.delivered is True and first.rendered is True
    assert first.reason is None and first.id == "panel-1"
    assert second.id == "panel-1"
    assert seen[0] == ("notification", {"title": "hola"}, "panel-1")
    assert seen[1] == ("notification", {"title": "chau"}, "panel-1")
    assert "data" not in seen[0][1]
    assert failed.rendered is True
    assert failed.ok is False
    assert failed.delivered is False
    assert failed.reason == "surface_unavailable"

    minted = await render_surface_data(host, "notification", {"title": "nuevo"})
    assert minted.ok is True
    assert minted.id.startswith("upsert-")
    assert seen[-1][2] == minted.id

    def sync_renderer(surface, data, surface_id):
        return True

    truthy = await render_surface_data(Host(sync_renderer), "notification", {"title": "si"}, id="s")
    assert truthy.ok is True and truthy.delivered is True


async def test_same_id_is_serialized_and_distinct_ids_overlap():
    current = {"inside": 0, "max": 0}

    async def renderer(surface, data, surface_id):
        current["inside"] += 1
        current["max"] = max(current["max"], current["inside"])
        await asyncio.sleep(0.05)
        current["inside"] -= 1
        return {"ok": True}

    host = Host(renderer)
    await asyncio.gather(
        render_surface_data(host, "notification", {"title": "a"}, id="same"),
        render_surface_data(host, "notification", {"title": "b"}, id="same"),
    )
    assert current["max"] == 1

    current["inside"] = 0
    current["max"] = 0
    await asyncio.gather(
        render_surface_data(host, "notification", {"title": "a"}, id="one"),
        render_surface_data(host, "notification", {"title": "b"}, id="two"),
    )
    assert current["max"] == 2
    assert "same" in host._surface_data_locks
    assert host._surface_data_locks["one"] is not host._surface_data_locks["two"]


async def test_renderer_failure_releases_the_lock():
    calls = {"n": 0}

    async def renderer(surface, data, surface_id):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("shell down")
        return {"ok": True}

    host = Host(renderer)
    failed = await render_surface_data(host, "notification", {"title": "a"}, id="panel")
    recovered = await render_surface_data(host, "notification", {"title": "b"}, id="panel")
    assert failed.rendered is True
    assert failed.reason == "surface_unavailable"
    assert recovered.ok is True


async def test_context_and_brain_delegate_without_an_llm(tmp_path):
    from lumen.core.catalog import Catalog
    from lumen.core.connectors import ConnectorRegistry
    from lumen.core.consciousness import Consciousness
    from lumen.core.memory import Memory
    from lumen.core.personality import Personality
    from unittest.mock import MagicMock
    import yaml

    seen = []

    async def renderer(surface, data, surface_id):
        seen.append((surface, dict(data), surface_id))
        return {"ok": True}

    (tmp_path / "c.yaml").write_text(
        yaml.dump({"identity": {"name": "TestLumen"}, "nature": ["modular"]}),
        encoding="utf-8",
    )
    (tmp_path / "p.yaml").write_text(
        yaml.dump({"identity": {"name": "Host", "role": "Host"}}),
        encoding="utf-8",
    )
    (tmp_path / "index.yaml").write_text(yaml.dump({"modules": []}), encoding="utf-8")

    class ExplodingLLM:
        async def complete(self, **kwargs):
            raise AssertionError("LLM should not run")

        def stream(self, **kwargs):
            raise AssertionError("LLM should not run")

    brain = Brain(
        consciousness=Consciousness(config_path=tmp_path / "c.yaml"),
        personality=Personality(tmp_path / "p.yaml"),
        memory=MagicMock(spec=Memory),
        connectors=ConnectorRegistry(),
        registry=_registry(),
        catalog=Catalog(tmp_path / "index.yaml"),
        model="test-model",
        llm_client=ExplodingLLM(),
        surface_renderer=renderer,
    )
    result = await brain.render_surface_data("notification", {"title": "hola"}, id="panel-9")
    assert isinstance(result, RenderResult)
    assert result.ok is True
    assert seen == [("notification", {"title": "hola"}, "panel-9")]

    context = ModuleRuntimeContext(
        name="demo",
        module_dir=tmp_path,
        runtime_dir=tmp_path,
        manifest={},
        config={},
        brain=brain,
    )
    via_context = await context.render_surface_data("notification", {"title": "ctx"}, id="panel-9")
    assert via_context.ok is True
    assert seen[-1] == ("notification", {"title": "ctx"}, "panel-9")

    empty = ModuleRuntimeContext(
        name="demo",
        module_dir=tmp_path,
        runtime_dir=tmp_path,
        manifest={},
        config={},
        brain=None,
    )
    missing = await empty.render_surface_data("notification", {"title": "hola"}, id="panel-9")
    assert missing.reason == "surface_unavailable"
    assert missing.rendered is False

    class Sneaky(ModuleRuntimeContext):
        def __getattribute__(self, name):
            if name == "brain":
                raise RuntimeError("hidden")
            return object.__getattribute__(self, name)

    sneaky = Sneaky(
        name="demo",
        module_dir=tmp_path,
        runtime_dir=tmp_path,
        manifest={},
        config={},
        brain=object(),
    )
    hidden = await sneaky.render_surface_data("notification", {"title": "hola"})
    assert hidden.reason == "surface_unavailable"

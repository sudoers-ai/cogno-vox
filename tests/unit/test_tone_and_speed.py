"""Free-form tone directive and per-call speed on a delivery profile.

Two per-call fields extend `DeliveryProfile` without changing anything that was there:

1. `instructions` — prose the caller already has in hand, appended after the rendered axes (or
   standing alone), reaching only an instruction engine's `instructions` field;
2. `speed` — a playback-rate multiplier for the `/v1/audio/speech` engines, clamped into the
   supported range and ignored (never an error) on engines that have no rate field.

A profile that sets neither takes the byte-identical path the code took before — pinned by the
existing `test_delivery.py::test_no_profile_is_the_old_behaviour`.
"""

from __future__ import annotations

import json

import httpx

import cogno_vox.synthesizer as syn_mod
from cogno_vox import (
    DeliveryProfile,
    ElevenLabsSynthesizer,
    FallbackSynthesizer,
    OpenAICompatSynthesizer,
    as_instructions,
    sanitize_delivery,
    shapes_delivery,
)


def _patch_async_client(monkeypatch, handler):
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        kwargs.pop("timeout", None)
        return real(*args, **kwargs)

    monkeypatch.setattr(syn_mod.httpx, "AsyncClient", factory)


# ── the free-form directive ───────────────────────────────────────────────

def test_a_free_form_directive_stands_alone_when_no_axis_rendered():
    assert as_instructions(DeliveryProfile(instructions="whisper softly")) == "whisper softly"


def test_a_free_form_directive_is_appended_after_the_rendered_axes():
    assert as_instructions(
        DeliveryProfile(style="warm", instructions="whisper softly")
    ) == "Speak warm and unhurried. whisper softly"


def test_no_directive_renders_exactly_as_before():
    assert as_instructions(DeliveryProfile(style="warm", pace="fast")) == (
        "Speak warm and unhurried, at a brisk pace.")
    assert as_instructions(DeliveryProfile()) == ""


def test_a_non_string_directive_is_dropped_by_kind_not_coerced():
    profile, dropped = sanitize_delivery({"instructions": 3})
    assert profile.instructions == "" and dropped == ["instructions=3"]


# ── the per-call speed ─────────────────────────────────────────────────────

def test_a_speed_in_range_is_kept():
    assert sanitize_delivery({"speed": 1.5})[0].speed == 1.5


def test_a_speed_out_of_range_is_clamped_not_dropped():
    # a continuous monotonic control: direction is unambiguous, so clamp rather than fall to
    # default (and never a value that would 400 the request).
    assert sanitize_delivery({"speed": 10.0})[0].speed == 4.0
    assert sanitize_delivery({"speed": 0.01})[0].speed == 0.25


def test_a_bad_speed_is_dropped_by_kind():
    profile, dropped = sanitize_delivery({"speed": "fast"})
    assert profile.speed == 0.0 and dropped == ["speed=fast"]
    profile, dropped = sanitize_delivery({"speed": True})     # bool is an int subclass — a bug
    assert profile.speed == 0.0 and "speed=True" in dropped
    assert sanitize_delivery({"speed": float("inf")})[0].speed == 0.0
    assert sanitize_delivery({"speed": -2})[0].speed == 0.0


# ── the profile carrier ────────────────────────────────────────────────────

def test_the_new_fields_make_a_profile_truthy():
    assert DeliveryProfile(instructions="x")
    assert DeliveryProfile(speed=1.1)
    assert not DeliveryProfile()


def test_sanitize_round_trips_a_profile_carrying_the_new_fields():
    # the first-branch guard: a DeliveryProfile → dict must carry the new keys, or they vanish.
    profile = DeliveryProfile(style="warm", instructions="soft", speed=1.2)
    out, dropped = sanitize_delivery(profile)
    assert out == profile and dropped == []


# ── who gets a speed, and what reaches the wire ────────────────────────────

def test_a_speed_only_profile_shapes_a_speed_capable_tier_without_a_dialect():
    kokoro = OpenAICompatSynthesizer(base_url="http://x/v1", model="kokoro", voice="af_alloy")
    # a tone needs a declared dialect, which a bare Kokoro does not have…
    assert not shapes_delivery(kokoro, DeliveryProfile(style="warm"))
    # …but a speed reaches it anyway, because /v1/audio/speech takes one.
    assert shapes_delivery(kokoro, DeliveryProfile(speed=1.2))


def test_a_parameter_engine_is_not_shaped_by_a_speed_only_profile():
    el = ElevenLabsSynthesizer(api_key="k")
    assert not shapes_delivery(el, DeliveryProfile(speed=1.2))


async def test_synthesize_shaped_sends_speed_and_instructions(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"AUDIO")

    _patch_async_client(monkeypatch, handler)
    backend = OpenAICompatSynthesizer(
        base_url="http://x/v1", model="gpt-4o-mini-tts", voice="alloy")
    audio = await backend.synthesize_shaped(
        "oi", DeliveryProfile(style="warm", instructions="softly", speed=0.9))

    assert audio == b"AUDIO"
    assert captured["body"]["speed"] == 0.9
    assert captured["body"]["instructions"] == "Speak warm and unhurried. softly"


async def test_plain_synthesize_sends_no_speed_or_instructions(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"AUDIO")

    _patch_async_client(monkeypatch, handler)
    backend = OpenAICompatSynthesizer(base_url="http://x/v1", model="kokoro", voice="af_alloy")
    await backend.synthesize("oi")

    assert "speed" not in captured["body"] and "instructions" not in captured["body"]


async def test_the_chain_applies_a_speed_only_profile_through_the_shaped_path(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"AUDIO")

    _patch_async_client(monkeypatch, handler)
    backend = OpenAICompatSynthesizer(base_url="http://x/v1", model="kokoro", voice="af_alloy")
    result = await FallbackSynthesizer([backend]).synthesize(
        "oi", delivery=DeliveryProfile(speed=1.3))

    assert result.audio == b"AUDIO"
    assert captured["body"]["speed"] == 1.3
    assert "instructions" not in captured["body"]       # no tone set → field absent

"""``cogno_vox.media.vision``: which model looks at a picture for a company, what it is asked, what is billed.

No model and no network: the chain and the model server are doubles.
"""

from __future__ import annotations

import hashlib
import logging
from types import SimpleNamespace

import httpx
import pytest

from cogno_vox import TierConfig, VisionError, VoxConfig, vision_providers
from cogno_vox.media import (
    VISION_REFUSALS,
    MediaUsage,
    OriginLabels,
    Seen,
    VisionGate,
    arm,
    build_vision_config,
    model_is_served,
    prompt_with_clause,
    read_vision_choice,
    unmetered,
    vision_personas,
    with_origin,
)
from cogno_vox.media import vision as media_vision
from cogno_vox.vision import DEFAULT_VISION_PROMPT

URL = "http://models.example:11434/v1"
OFFER = ("openai", "anthropic")
LABELS = OriginLabels(image="[picture]", video="[video]", document="[document]",
                      document_pages="[document, {total} pages]",
                      document_partial="[document, {read} of {total} pages]")


# ── how a choice is read ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("choice, read", [
    ("ollama:look:3b", (("local", "look:3b"), "ollama_prefix")),
    ("  OLLAMA : look ", (("local", "look"), "ollama_prefix")),
    ("look", (("local", "look"), "bare_name")), ("  look  ", (("local", "look"), "bare_name")),
    ("local:look:3b", (("local", "look:3b"), "")), ("OpenAI:see-1", (("openai", "see-1"), "")),
    ("opnai:see-1", (("opnai", "see-1"), "")), ("look:3b", (("look", "3b"), "")),
    ("", (None, "")), ("   ", (None, "")), (None, (None, "")), (3, (None, "")),
])
def test_a_choice_and_the_correction_that_was_made(choice, read):
    assert read_vision_choice(choice) == read


def _tiers(choice, **kw) -> "list[tuple[str, str]]":
    config = build_vision_config(choice, **{"local_url": URL, "local_model": "eye", "cloud": OFFER, **kw})
    return [(t.provider, t.model) for t in config.vision_tiers]


@pytest.mark.parametrize("choice, shape", [("ollama:look:3b", "ollama_prefix"), ("look", "bare_name")])
def test_the_two_other_spellings_of_a_self_hosted_model_build_that_model(choice, shape, caplog):
    caplog.set_level(logging.INFO, logger="cogno_vox.media.vision")
    assert _tiers(choice)[0] == ("local", choice.removeprefix("ollama:"))
    assert [r.getMessage().rsplit(" ", 1)[0] for r in caplog.records] == [
        f"event=vision_choice_read_as_local shape={shape}"]


def test_the_line_counts_and_never_carries_what_a_person_typed(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="cogno_vox.media.vision")
    monkeypatch.setattr(media_vision, "_READ_AS_LOCAL", {})
    for choice in ("ollama:zebra-1", "ollama:zebra-1", "giraffe-2"):
        _tiers(choice)
    lines = [r.getMessage() for r in caplog.records]
    assert [line.rsplit("count=", 1)[1] for line in lines] == ["1", "2", "1"]
    assert not any("zebra" in line or "giraffe" in line for line in lines)


@pytest.mark.parametrize("choice", [
    None, "", "  ", "local:", "gemini:see-1",
    "opnai:see-1",                      # a typing error is not sent to the model server as a model
    "look:3b", "groq:see-1",            # a model server's own spelling; a provider that is not offered
])
def test_anything_else_runs_the_hosts_own_model_and_says_nothing(choice, caplog):
    caplog.set_level(logging.INFO, logger="cogno_vox.media.vision")
    assert _tiers(choice, key="k-1") == [("local", "eye")]
    assert caplog.records == []


# ── which models ─────────────────────────────────────────────────────────────────────────────


def test_a_cloud_choice_with_a_key_goes_first():
    config = build_vision_config("openai:see-1", key="k-1", local_url=URL, local_model="eye", cloud=OFFER)
    assert config.vision_tiers == (
        TierConfig(provider="openai", model="see-1", base_url="https://api.openai.com/v1", api_key="k-1"),
        TierConfig(provider="local", model="eye", base_url=URL))


def test_a_picture_does_not_leave_on_the_operators_key(monkeypatch):
    """A cloud tier with no key would be given the one in the environment of the process."""
    monkeypatch.setenv("OPENAI_API_KEY", "operators-own")
    assert _tiers("openai:see-1") == [("local", "eye")]
    assert _tiers("openai:see-1", local_url="") == []
    for almost in (None, 0, 1, "true"):
        assert _tiers("openai:see-1", keyless_cloud=almost) == [("local", "eye")]
    assert _tiers("openai:see-1", keyless_cloud=True) == [("openai", "see-1"), ("local", "eye")]
    assert _tiers("groq:see-1", keyless_cloud=True) == [("local", "eye")]


def test_every_provider_of_the_package_may_be_offered():
    assert _tiers("grok:see-1", key="k", cloud=tuple(vision_providers()))[0] == ("grok", "see-1")


def test_a_second_model_is_behind_the_first_only_when_the_host_names_one():
    assert _tiers("local:look", second_local_model="spare") == [("local", "look"), ("local", "spare")]
    assert _tiers("local:spare", second_local_model="spare") == [("local", "spare")]
    assert _tiers("local:look", second_local_model="spare", local_url="") == []


# ── is the model there ───────────────────────────────────────────────────────────────────────


def _server(tags=None, models=None, asked=None, status=200) -> httpx.AsyncClient:
    def answer(request: httpx.Request) -> httpx.Response:
        if asked is not None:
            asked.append(str(request.url))
        body = tags if request.url.path.endswith("/api/tags") else models
        return httpx.Response(503) if body is None else httpx.Response(status, json=body)
    return httpx.AsyncClient(transport=httpx.MockTransport(answer))


@pytest.mark.parametrize("tags, models, there", [
    ({"models": [{"name": "moth"}, {"name": "eye"}]}, None, True),
    ({"models": [{"name": "eye:latest"}]}, None, True),
    (None, {"data": [{"id": "moth"}, {"id": "eye"}]}, True),
    ({"models": []}, {"data": [{"id": "eye"}]}, True),
    ({"models": [{"name": "eyebrow"}]}, {"data": [{"id": "eye:latest"}]}, False),
    (None, None, False), ({}, {}, False), ({"models": None}, {"data": [{"id": "eye"}]}, False),
    (["eye"], None, False),
])
async def test_a_model_is_there_only_when_the_server_says_so(tags, models, there):
    async with _server(tags, models) as client:
        assert await model_is_served(URL, "eye", timeout_s=1, client=client) is there


async def test_an_answer_that_is_an_error_is_not_a_yes():
    both = {"models": [{"name": "eye"}], "data": [{"id": "eye"}]}
    async with _server(both, both, status=500) as client:
        assert await model_is_served(URL, "eye", timeout_s=1, client=client) is False


async def test_the_server_is_asked_in_its_own_way_first():
    asked: "list[str]" = []
    async with _server({}, {}, asked) as client:
        await model_is_served(URL, "eye", timeout_s=1, client=client)
        assert await model_is_served(URL, "eye:7b", timeout_s=1, client=_server({"models": [{"name": "eye"}]}))
    assert asked == ["http://models.example:11434/api/tags", "http://models.example:11434/v1/models"]


async def test_no_model_name_is_no_model_and_no_question():
    asked: "list[str]" = []
    assert await model_is_served(URL, "", timeout_s=1, client=_server({"models": [{}]}, None, asked)) is False
    assert asked == []


async def test_a_client_of_its_own_is_closed(monkeypatch):
    made = [_server({"models": [{"name": "eye"}]})]
    asked: "list[dict]" = []
    monkeypatch.setattr("cogno_vox.media.vision.httpx.AsyncClient", lambda **kw: asked.append(kw) or made[0])
    assert await model_is_served(URL, "eye", timeout_s=1.5) is True
    assert asked == [{"timeout": 1.5}] and made[0].is_closed is True


async def test_a_client_that_was_handed_in_stays_open():
    async with _server({"models": [{"name": "eye"}]}) as client:
        await model_is_served(URL, "eye", timeout_s=1, client=client)
        assert client.is_closed is False


@pytest.mark.parametrize("available, armed", [(True, True), (False, False), (None, False), (1, False), ("yes", False)])
def test_a_gate_is_armed_only_by_a_model_that_answered(available, armed, caplog):
    caplog.set_level(logging.INFO, logger="cogno_vox.media.vision")
    gate = object()
    assert (arm(gate, available=available) is gate) is armed
    assert (arm(gate, available=available) is None) is not armed
    assert {(r.levelname, r.getMessage().split(" ")[0]) for r in caplog.records} == {
        ("INFO", "event=vision_armed") if armed else ("WARNING", "event=vision_disarmed")}


# ── what is said around a description ────────────────────────────────────────────────────────


@pytest.mark.parametrize("mime, read, total, label", [
    ("image/png", 0, 0, "[picture]"), ("", 0, 0, "[picture]"), ("video/mp4", 0, 0, "[video]"),
    ("application/pdf", 0, 0, "[document]"), ("application/pdf", 3, 3, "[document, 3 pages]"),
    ("application/pdf", 0, 8, "[document, 8 pages]"), ("application/pdf", 5, 8, "[document, 5 of 8 pages]"),
    ("image/png", 1, 4, "[document, 1 of 4 pages]"), ("image/png", 0, 1, "[document, 1 pages]"),
])
def test_a_description_says_what_was_sent(mime, read, total, label):
    assert with_origin("A red kite.", LABELS, mime=mime, pages_read=read, pages_total=total) == \
        f"{label} A red kite."
    assert with_origin("", LABELS, mime=mime, pages_read=read, pages_total=total) == label


def test_a_label_with_no_pages_named_is_the_plain_one():
    assert LABELS.label("application/pdf") == "[document]"
    assert LABELS.label("application/pdf", 4) == "[document]"
    assert with_origin("A red kite.", LABELS) == "[picture] A red kite."


@pytest.mark.parametrize("wrong", [
    {"document_pages": "[document]"}, {"document_partial": "[{read} pages]"}, {"document_partial": "[{total}]"}])
def test_a_label_that_would_hide_the_missing_pages_is_refused(wrong):
    with pytest.raises(ValueError):
        OriginLabels(**{**LABELS.__dict__, **wrong})


def test_a_clause_is_added_to_a_request_and_never_replaces_it():
    assert prompt_with_clause("  List the tools.\n", "Copy any number.") == "List the tools.\nCopy any number."
    assert prompt_with_clause("", "Copy any number.") == DEFAULT_VISION_PROMPT + "\nCopy any number."
    assert prompt_with_clause("  ", "Copy any number.") == DEFAULT_VISION_PROMPT + "\nCopy any number."
    assert prompt_with_clause("  List the tools.\n", "") == "  List the tools.\n"
    assert prompt_with_clause("", "") == ""


def test_the_default_request_is_what_it_was():
    """A model reads these bytes. A change to them is measured on pictures first, and then written here."""
    assert hashlib.sha256(DEFAULT_VISION_PROMPT.encode()).hexdigest() == (
        "87ed761530e22fc34d255055156d4d273f9371ddd82445e31f94b37abc441f74")


def test_the_settings_that_read_a_picture_are_of_whoever_answers():
    assert vision_personas(("clerk", "guide"), "base") == ("clerk", "guide")
    assert vision_personas((), "base") == ("base",) == vision_personas(None, "base")
    assert vision_personas(("clerk",), "base", room="host") == ("host",)


# ── the gate ─────────────────────────────────────────────────────────────────────────────────


class _World:
    def __init__(self, *, plan=True, key="k-1", choice="openai:see-1", summary="A red kite.", tier="openai:see-1",
                 result=True, pages=(0, 0), tokens=(12, 5), fails=None):
        self.plan, self.key, self.routing = plan, key, {"vision": choice}
        self.answer = SimpleNamespace(
            summary=summary, tier=tier, tokens_in=tokens[0], tokens_out=tokens[1], pdf_pages_read=pages[0],
            pdf_total_pages=pages[1]) if result else None
        self.fails = fails
        self.usage: "list[MediaUsage]" = []
        self.asked: "list[tuple]" = []
        self.configs: "list[VoxConfig]" = []

    async def cloud_allowed(self, company):
        self.asked.append(("plan", company))
        return self.plan

    async def key_for(self, company, provider):
        self.asked.append(("key", company, provider))
        return self.key

    async def choices(self, company):
        return self.routing

    async def on_usage(self, usage):
        self.usage.append(usage)

    def chain(self, config):
        self.configs.append(config)
        return self

    async def analyze(self, media, filename_or_mime, prompt):
        self.asked.append((media, filename_or_mime, prompt))
        if self.fails:
            raise self.fails
        return self.answer

    async def look(self, *, gate=None, **kw) -> Seen:
        made = VisionGate(**{
            "cloud_allowed": self.cloud_allowed, "on_usage": self.on_usage, "local_url": URL, "local_model": "eye",
            "labels": LABELS, "max_bytes": 10, "key_for": self.key_for, "routing": self.choices, "cloud": OFFER,
            "make_analyzer": self.chain, **(gate or {})})
        return await made.analyze(**{"company": "acme", "person": "p-1", "media": b"pixels", "mime": "image/png",
                                     "enabled": True, "session": "s-1", **kw})


async def test_a_picture_is_read_labelled_and_billed():
    world = _World()
    assert await world.look(prompt="List the toys.") == Seen(text="[picture] A red kite.", tier="openai:see-1")
    assert world.asked == [("plan", "acme"), ("key", "acme", "openai"), (b"pixels", "image/png", "List the toys.")]
    assert [(t.provider, t.api_key) for t in world.configs[0].vision_tiers] == [("openai", "k-1"), ("local", "")]
    assert world.usage == [MediaUsage(
        kind="vision", company="acme", person="p-1", session="s-1", tier="openai:see-1", chars=21, tokens_in=12,
        tokens_out=5)]
    assert world.usage[0].tokens_reported is True


async def test_the_clause_reaches_the_model_behind_the_request():
    world = _World()
    await world.look(clause="Copy any number.")
    await world.look()
    assert [a[2] for a in world.asked if a[0] == b"pixels"] == [DEFAULT_VISION_PROMPT + "\nCopy any number.", ""]


async def test_a_document_says_how_much_of_it_was_read():
    seen = await _World(pages=(5, 8)).look(mime="application/pdf")
    assert seen.text == "[document, 5 of 8 pages] A red kite."


@pytest.mark.parametrize("plan", [False, None, 1, "true"], ids=repr)
async def test_a_plan_without_the_cloud_sends_no_picture_there(plan, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "operators-own")
    world = _World(plan=plan)
    await world.look()
    assert [t.provider for t in world.configs[0].vision_tiers] == ["local"]
    assert not any(a[0] == "key" for a in world.asked)
    await world.look(gate={"keyless_cloud": True, "second_local_model": "spare"})
    assert [t.provider for t in world.configs[1].vision_tiers] == ["openai", "local", "local"]


@pytest.mark.parametrize("choice", ["ollama:look", "look", "local:look", "groq:see-1", "", None])
async def test_no_key_is_read_for_a_model_that_needs_none_or_is_not_offered(choice):
    world = _World(choice=choice)
    await world.look()
    assert not any(a[0] == "key" for a in world.asked)
    assert [t.provider for t in world.configs[0].vision_tiers] == ["local"]


async def test_a_host_with_no_keys_and_no_choices_gets_its_own_model():
    world = _World(key=None)
    await world.look(gate={"keyless_cloud": True})
    assert world.configs.pop().vision_tiers[0].api_key == ""
    await world.look()
    await world.look(gate={"key_for": None})
    await world.look(gate={"routing": None})
    world.routing = None
    await world.look()
    assert [[t.provider for t in c.vision_tiers] for c in world.configs] == [["local"]] * 4


@pytest.mark.parametrize("enabled", [False, None, 0, 1, "true"], ids=repr)
async def test_only_true_lets_a_persona_look(enabled):
    world = _World()
    assert await world.look(enabled=enabled) == Seen(refusal="disabled")
    assert world.asked == [] and world.usage == []


async def test_nothing_sent_and_too_much_sent():
    world = _World()
    assert await world.look(media=b"") == Seen(text="")
    assert await world.look(media=b"x" * 11) == Seen(refusal="too_large")
    assert world.asked == []
    assert (await world.look(media=b"x" * 10)).text


@pytest.mark.parametrize("plan, refusal", [(True, "not_configured"), (False, "not_in_plan")])
async def test_nothing_to_run_is_said_before_any_call(plan, refusal):
    world = _World(plan=plan, key="")
    assert await world.look(gate={"local_url": "", "local_model": ""}) == Seen(refusal=refusal)
    assert world.configs == [] and world.usage == [] and refusal in VISION_REFUSALS


@pytest.mark.parametrize("tier, provider", [("openai:see-1", "openai"), ("typed-by-a-person:x", "other")])
async def test_a_model_that_declined_is_not_the_persons_message_and_is_billed(tier, provider, caplog):
    caplog.set_level(logging.INFO, logger="cogno_vox.media.vision")
    world = _World(summary="I'm sorry, but I can't describe this image.", tier=tier)
    assert await world.look() == Seen(refusal="unreadable", tier=tier)
    assert len(world.usage) == 1 and world.usage[0].tier == tier
    assert [r.getMessage() for r in caplog.records] == [f"event=vision_refused provider={provider}"]


async def test_a_model_that_wrote_nothing():
    world = _World(summary="", tier="", tokens=(0, 0))
    assert await world.look() == Seen(text="[picture]", tier="openai:see-1")
    assert world.usage[0].tokens_reported is False
    unsaid = _World(summary=None)
    assert (await unsaid.look()).text == "[picture]"
    silent = _World(result=False)
    assert await silent.look() == Seen(text="") and silent.usage == []


async def test_a_chain_of_the_hosts_own_may_answer_with_a_summary_alone():
    world = _World()
    world.answer = SimpleNamespace(summary="A red kite.")
    assert await world.look(mime="application/pdf") == Seen(text="[document] A red kite.", tier="openai:see-1")
    assert (world.usage[0].tokens_in, world.usage[0].tokens_out) == (0, 0)


async def test_models_that_all_failed_are_the_callers_to_handle():
    with pytest.raises(VisionError):
        await _World(fails=VisionError("none")).look()


@pytest.mark.parametrize("company", ["", " ", None], ids=repr)
async def test_a_company_is_required(company):
    world = _World()
    with pytest.raises(ValueError):
        await world.look(company=company)
    assert world.asked == []


@pytest.mark.parametrize("wrong, error", [
    ({"on_usage": None}, TypeError), ({"max_bytes": 0}, ValueError), ({"local_model": ""}, ValueError),
    ({"cloud": "openai"}, ValueError)], ids=repr)
async def test_a_gate_that_could_not_do_its_work_is_not_built(wrong, error):
    with pytest.raises(error):
        await _World().look(gate=wrong)


def test_the_description_is_not_in_a_repr():
    assert "kite" not in repr(Seen(text="[picture] A red kite.", tier="openai:see-1"))


async def test_the_default_chain_is_the_packages_own():
    gate = VisionGate(cloud_allowed=_World().cloud_allowed, on_usage=unmetered, local_url=URL, local_model="eye",
                      labels=LABELS, max_bytes=10)
    chain = gate._make_analyzer(build_vision_config("", local_url=URL, local_model="eye"))
    assert [b.name for b in chain.backends] == ["local:eye"]

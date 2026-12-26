"""``cogno_vox.media.audio``: which engine hears and speaks for a company, with which voice, and what is billed.

No engine and no network: the chains are replaced by doubles that keep the config they were built with.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from cogno_vox import DeliveryProfile, SynthesisError, TierConfig, TranscriptionError, VoxConfig
from cogno_vox.media import (
    AUDIO_REFUSALS,
    AudioGate,
    ExpressiveTier,
    Heard,
    MediaUsage,
    VoiceBook,
    build_stt_config,
    build_tts_config,
    split_choice,
    unmetered,
)
from cogno_vox.media import audio as media_audio

STT, TTS = "http://stt.example/v1", "http://tts.example/v1"
BOOK = VoiceBook(
    by_language={"pt": "ana", "en": "beth", "fr": "claire"}, masculine={"pt": "bruno", "en": "carl"},
    default="beth", default_language="en",
    cloud={"openai": {"masculine": "onyx", "feminine": "nova"}})
SLOW = ExpressiveTier(provider="dia", model="stage-voice", url="http://slow.example/v1", timeout_s=90.0,
                      dialect="dia")


def _names(tiers) -> "list[tuple[str, str]]":
    return [(t.provider, t.model) for t in tiers]


# ── a choice ─────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("choice, read", [
    ("openai:hear-1", ("openai", "hear-1")),
    ("  OpenAI : hear-1 ", ("openai", "hear-1")),
    ("local:maker/model:tag", ("local", "maker/model:tag")),
    (":m", ("", "m")),
    ("hear-1", None), ("", None), ("  ", None), (None, None), (7, None),
])
def test_a_choice_is_a_provider_and_a_model(choice, read):
    assert split_choice(choice) == read


# ── speech to text: which engines ────────────────────────────────────────────────────────────


def _stt(choice, **kw):
    return build_stt_config(choice, **{"local_url": STT, "local_model": "small", "cloud": ("openai", "groq"),
                                       **kw}).transcribe_tiers


def test_the_chosen_cloud_engine_goes_first_and_the_self_hosted_one_stays_behind_it():
    first, second = _stt("groq:hear-2", key="k-1")
    assert first == TierConfig(provider="groq", model="hear-2", base_url="https://api.groq.com/openai/v1",
                               api_key="k-1")
    assert second == TierConfig(provider="local", model="small", base_url=STT)


@pytest.mark.parametrize("choice, kw", [
    (None, {}), ("", {"key": "k"}), ("openai:hear-1", {}), ("acme:hear-1", {"key": "k"}),
    ("openai:hear-1", {"key": "k", "cloud": ()}), ("openai:hear-1", {"key": "k", "cloud": ("groq",)}),
])
def test_without_a_key_an_offer_or_a_choice_the_self_hosted_engine_answers_alone(choice, kw):
    assert _names(_stt(choice, **kw)) == [("local", "small")]


def test_a_local_choice_changes_the_model_of_the_self_hosted_engine():
    assert _names(_stt("local:large")) == [("local", "large")]
    assert _names(_stt("local:")) == [("local", "small")]


def test_no_address_is_no_tier():
    assert _stt("local:large", local_url="") == ()


@pytest.mark.parametrize("cloud", ["openai", ("openai", "nowhere")])
def test_an_offer_is_a_collection_of_known_providers(cloud):
    with pytest.raises(ValueError):
        _stt("openai:hear-1", cloud=cloud)


# ── text to speech: which engines, which voice ───────────────────────────────────────────────


def _tts(choice, **kw):
    return build_tts_config(choice, **{"local_url": TTS, "local_model": "chorus", "voices": BOOK,
                                       "cloud": ("openai",), "expressive": SLOW, **kw}).synthesize_tiers


def test_each_engine_speaks_with_a_voice_of_its_own():
    cloud, local = _tts("openai:say-1", key="k-1", language="pt-BR", gender="masculine", audio_format="mp3")
    assert (cloud.provider, cloud.voice, cloud.api_key, cloud.response_format, cloud.base_url) == (
        "openai", "onyx", "k-1", "mp3", "https://api.openai.com/v1")
    assert (local.provider, local.voice, local.api_key, local.response_format, local.base_url) == (
        "local", "bruno", "", "mp3", TTS)


def test_the_operators_voice_wins_on_every_engine():
    assert [t.voice for t in _tts("openai:say-1", key="k", voice="dora", language="fr")] == ["dora", "dora"]


def test_only_a_model_that_is_listed_is_told_a_delivery():
    kw = {"key": "k", "delivery_dialects": {"openai:say-2": "instructions"}}
    assert [t.delivery_dialect for t in _tts("openai:say-2", **kw)] == ["instructions", ""]
    assert [t.delivery_dialect for t in _tts("openai:say-1", **kw)] == ["", ""]


def test_the_expressive_engine_is_used_only_in_a_turn_with_a_cue():
    slow, local = _tts("dia:drama", with_cue=True)
    assert slow == TierConfig(provider="dia", model="drama", base_url="http://slow.example/v1",
                              response_format="opus", timeout=90.0, emotion_dialect="dia")
    assert local.provider == "local"
    assert _names(_tts("dia:", with_cue=True))[0] == ("dia", "stage-voice")
    assert _names(_tts("dia:drama")) == [("local", "chorus")]
    assert _names(_tts("dia:drama", with_cue=True, expressive=None)) == [("local", "chorus")]
    absent = ExpressiveTier(provider="dia", model="m", url="", timeout_s=1.0, dialect="dia")
    assert _names(_tts("dia:drama", with_cue=True, expressive=absent)) == [("local", "chorus")]


@pytest.mark.parametrize("choice, kw", [
    ("openai:say-1", {}), ("acme:say-1", {"key": "k"}), ("groq:say-1", {"key": "k"}), (None, {"key": "k"})])
def test_a_cloud_voice_needs_a_key_and_an_offer(choice, kw):
    assert _names(_tts(choice, **kw)) == [("local", "chorus")]


def test_a_local_choice_and_no_address_for_the_voice():
    assert _names(_tts("local:solo")) == [("local", "solo")]
    assert _names(_tts("local:")) == [("local", "chorus")]
    assert _tts("local:solo", local_url="") == ()


@pytest.mark.parametrize("choice, kw, engine", [
    ("openai:say-1", {"key": "k", "gender": "neutral"}, "openai"),
    ("dia:drama", {"with_cue": True, "gender": "masculine"}, "expressive"),
])
def test_an_engine_that_cannot_keep_the_gender_says_so(choice, kw, engine, caplog):
    _tts(choice, **kw)
    assert [r.getMessage().split(" — ")[0] for r in caplog.records] == [
        f"event=voice_gender_not_honoured engine={engine}"]
    caplog.clear()
    _tts(choice, **{**kw, "gender": ""})
    _tts("openai:say-1", key="k", gender="masculine")
    _tts(None, gender="neutral")
    assert caplog.records == []


@pytest.mark.parametrize("language, gender, voice", [
    ("pt", "", "ana"), ("PT-br", "feminine", "ana"), ("pt", "Masculine ", "bruno"),
    ("fr", "masculine", "claire"),      # no masculine voice in French: the language comes first
    ("", "", "beth"), ("xx", "", "beth"),
    ("xx", "masculine", "carl"),        # no language to keep: the default one, in the right voice
    (None, None, "beth"),
])
def test_a_text_is_read_by_a_voice_of_its_language(language, gender, voice):
    assert BOOK.for_language(language, gender) == voice
    assert BOOK.for_provider("Local ", language, gender) == voice


def test_a_book_without_a_masculine_default_keeps_the_default():
    assert VoiceBook(by_language={}, default="beth").for_language("xx", "masculine") == "beth"


@pytest.mark.parametrize("provider, gender, voice", [
    ("openai", " Feminine", "nova"), ("openai", "", ""), ("openai", None, ""), ("groq", "masculine", ""), (None, "", "beth")])
def test_a_cloud_engine_is_never_given_a_voice_of_another(provider, gender, voice):
    assert BOOK.for_provider(provider, "en", gender) == voice


# ── the gate ─────────────────────────────────────────────────────────────────────────────────


class _World:
    """The host and the engines: what they were asked, and what they answer."""

    def __init__(self, *, plan=True, key="k-1", routing=None, text="bom dia", audio=b"clip", fmt="mp3",
                 tier="openai:m", fails=None, ledger_fails=False):
        self.plan, self.key, self.routing = plan, key, routing
        self.answer = SimpleNamespace(text=text, audio=audio, fmt=fmt, tier=tier)
        self.fails, self.ledger_fails = fails, ledger_fails
        self.usage: "list[MediaUsage]" = []
        self.keys: "list[tuple[str, str]]" = []
        self.configs: "list[VoxConfig]" = []
        self.calls: "list[tuple]" = []

    async def cloud_allowed(self, company):
        self.calls.append(("plan", company))
        return self.plan

    async def key_for(self, company, provider):
        self.keys.append((company, provider))
        return self.key

    async def choices(self, company):
        return self.routing

    async def on_usage(self, usage):
        if self.ledger_fails:
            raise RuntimeError("sk-secret")
        self.usage.append(usage)

    def chain(self, config):
        self.configs.append(config)
        return self

    async def transcribe(self, audio, filename):
        self.calls.append((audio, filename))
        if self.fails:
            raise self.fails
        return self.answer

    async def synthesize(self, text, **extras):
        self.calls.append((text, extras))
        if self.fails:
            raise self.fails
        return self.answer

    def gate(self, **kw) -> AudioGate:
        return AudioGate(**{
            "cloud_allowed": self.cloud_allowed, "on_usage": self.on_usage, "local_url": STT,
            "local_model": "small", "tts_url": TTS, "tts_model": "chorus", "voices": BOOK, "max_bytes": 10,
            "key_for": self.key_for, "routing": self.choices, "cloud_stt": ("openai",), "cloud_tts": ("openai",),
            "expressive": SLOW, "make_transcriber": self.chain, "make_synthesizer": self.chain, **kw})

    async def hear(self, audio=b"note", company="acme", **kw):
        return await self.gate(**kw).transcribe(company=company, person="p-1", audio=audio,
                                                mime="audio/mp4; x=1", session="s-1")

    async def say(self, text="Bom dia", company="acme", gate=None, **kw):
        return await self.gate(**(gate or {})).synthesize(company=company, person="p-1", text=text,
                                                          session="s-1", **kw)


async def test_a_voice_note_is_heard_by_the_chosen_engine_and_billed():
    world = _World(routing={"stt": "openai:hear-1"})
    assert await world.hear() == Heard(text="bom dia")
    assert _names(world.configs[0].transcribe_tiers) == [("openai", "hear-1"), ("local", "small")]
    assert world.configs[0].transcribe_tiers[0].api_key == "k-1"
    assert world.keys == [("acme", "openai")]
    assert world.calls == [("plan", "acme"), (b"note", "audio.m4a")]
    assert world.usage == [MediaUsage(kind="stt", company="acme", person="p-1", session="s-1", chars=7,
                                      tier="openai:m")]


@pytest.mark.parametrize("plan", [False, None, 0, 1, "true", "yes"], ids=repr)
async def test_only_true_opens_the_cloud_and_no_key_is_read_without_it(plan):
    world = _World(plan=plan, routing={"stt": "openai:hear-1", "tts": "openai:say-1"})
    await world.hear()
    await world.say()
    assert _names(world.configs[0].transcribe_tiers) == [("local", "small")]
    assert _names(world.configs[1].synthesize_tiers) == [("local", "chorus")]
    assert world.keys == []


@pytest.mark.parametrize("choice", ["acme:hear-1", "groq:hear-1", "local:big", "dia:drama", "hear-1"])
async def test_a_key_is_read_only_for_a_provider_that_is_offered(choice):
    world = _World(routing={"stt": choice, "tts": choice})
    await world.hear()
    await world.say(emotion="chuckle")
    assert world.keys == []


async def test_a_host_with_no_keys_and_no_choices_gets_the_self_hosted_engines():
    world = _World(routing={"stt": "openai:hear-1"})
    await world.hear(key_for=None)
    await world.hear(routing=None)
    world.routing = None
    await world.hear()
    world.key = None
    world.routing = {"stt": "openai:hear-1"}
    await world.hear()
    assert [_names(c.transcribe_tiers) for c in world.configs] == [[("local", "small")]] * 4


@pytest.mark.parametrize("size, refused", [(10, ""), (11, "too_large")])
async def test_a_note_over_the_limit_is_not_listened_to(size, refused):
    world = _World()
    heard = await world.hear(b"x" * size)
    assert heard.refusal == refused and bool(world.configs) is not bool(refused)
    assert (heard.text is None) is bool(refused)


@pytest.mark.parametrize("plan, refusal", [(True, "not_configured"), (False, "not_in_plan")])
async def test_nothing_to_run_is_said_before_any_call(plan, refusal, caplog):
    caplog.set_level(logging.INFO, logger="cogno_vox.media.audio")
    world = _World(plan=plan, key="", routing={"stt": "openai:hear-1"})
    assert await world.hear(local_url="", local_model="") == Heard(refusal=refusal)
    assert refusal in AUDIO_REFUSALS and world.configs == [] and world.usage == []
    assert [r.getMessage() for r in caplog.records] == [f"event=voice_note_refused reason={refusal}"]


@pytest.mark.parametrize("text", ["", None], ids=repr)
async def test_an_empty_transcript_is_not_billed(text):
    world = _World(text=text)
    assert await world.hear() == Heard(text="")
    assert world.usage == []


async def test_a_chain_that_does_not_name_its_tier_is_billed_as_the_one_tried_first():
    for unnamed in ("", None):
        world = _World(tier=unnamed, routing={"stt": "openai:hear-1", "tts": "openai:say-1"})
        await world.hear()
        await world.say()
        assert [u.tier for u in world.usage] == ["openai:hear-1", "openai:say-1"]


async def test_engines_that_all_failed_are_the_callers_to_handle():
    with pytest.raises(TranscriptionError):
        await _World(fails=TranscriptionError("none")).hear()


async def test_a_ledger_that_fails_costs_the_bill_and_not_the_message(caplog):
    world = _World(ledger_fails=True)
    assert (await world.hear()).text == "bom dia"
    assert await world.say() == (b"clip", "mp3")
    lines = [r.getMessage() for r in caplog.records]
    assert lines == ["event=media_usage_lost kind=stt error=RuntimeError",
                     "event=media_usage_lost kind=tts error=RuntimeError"]


async def test_a_reply_is_spoken_and_billed_by_its_characters():
    world = _World(routing={"tts": "openai:say-1"})
    assert await world.say("Até amanhã", language="pt", gender="masculine") == (b"clip", "mp3")
    assert [t.voice for t in world.configs[0].synthesize_tiers] == ["onyx", "bruno"]
    assert world.calls[-1] == ("Até amanhã", {})
    assert world.usage == [MediaUsage(kind="tts", company="acme", person="p-1", session="s-1", chars=10,
                                      tier="openai:m")]


async def test_a_clip_with_no_container_named_is_in_the_one_that_was_asked_for():
    assert await _World(fmt="").say(gate={"audio_format": "ogg"}) == (b"clip", "ogg")


async def test_the_cue_and_the_delivery_reach_the_chain_only_when_there_is_one():
    world = _World(routing={"tts": "dia:drama"})
    await world.say(emotion="chuckle", delivery={"pace": "slow"})
    await world.say(delivery=DeliveryProfile(style="warm"))
    await world.say(delivery={"pace": ""})
    assert _names(world.configs[0].synthesize_tiers)[0] == ("dia", "drama")
    assert _names(world.configs[1].synthesize_tiers) == [("local", "chorus")]
    assert [c[1] for c in world.calls if c[0] != "plan"] == [
        {"emotion": "chuckle", "delivery": DeliveryProfile(pace="slow")},
        {"delivery": DeliveryProfile(style="warm")}, {}]


async def test_the_gate_hands_its_settings_to_the_chain():
    world = _World(routing={"tts": "openai:say-2"})
    await world.say(gate={"delivery_dialects": {"openai:say-2": "instructions"}, "tts_voice": "dora",
                          "audio_format": "wav"})
    cloud, local = world.configs[0].synthesize_tiers
    assert (cloud.delivery_dialect, cloud.voice, cloud.response_format) == ("instructions", "dora", "wav")
    assert (local.delivery_dialect, local.voice, local.response_format) == ("", "dora", "wav")


async def test_nothing_to_say_and_no_voice_are_a_text_reply():
    world = _World()
    assert await world.say("") is None and world.calls == []
    assert await world.say(gate={"tts_url": "", "tts_model": ""}) is None
    assert await _World(audio=b"").say() is None
    assert world.usage == [] and world.configs == []


async def test_engines_that_failed_to_speak_leave_a_text_reply_and_the_class_of_the_error(caplog):
    world = _World(fails=SynthesisError("sk-secret"))
    assert await world.say() is None
    assert world.usage == []
    assert [r.getMessage() for r in caplog.records] == ["event=speech_failed error=SynthesisError status=none"]


@pytest.mark.parametrize("given, detected, voice", [
    ("fr", "pt", "claire"), ("", "pt", "ana"), ("", None, "beth"), ("", ZeroDivisionError(), "beth")], ids=repr)
async def test_the_language_is_read_from_the_text_only_when_nobody_said_it(given, detected, voice):
    def detect(text):
        assert text == "Bom dia" and not given
        if isinstance(detected, Exception):
            raise detected
        return detected
    world = _World()
    await world.say(language=given, gate={"detect_language": detect})
    assert world.configs[0].synthesize_tiers[0].voice == voice


async def test_the_personas_gender_is_asked_only_when_it_is_not_given_and_can_matter(caplog):
    asked = []

    async def gender(company):
        asked.append(company)
        return "masculine"

    async def broken(company):
        raise KeyError("sk-secret")

    world = _World()
    await world.say(language="pt", gate={"voice_gender": gender})
    await world.say(language="pt", gender="feminine", gate={"voice_gender": gender})
    await world.say(language="pt", gate={"voice_gender": gender, "tts_voice": "dora"})
    assert asked == ["acme"]
    await world.say(language="pt", gate={"voice_gender": broken})
    assert [c.synthesize_tiers[0].voice for c in world.configs] == ["bruno", "ana", "dora", "ana"]
    assert [r.getMessage() for r in caplog.records] == ["event=voice_gender_unread error=KeyError"]


async def test_a_delivery_nobody_can_read_is_logged_once_for_each_kind_and_without_its_value(caplog, monkeypatch):
    monkeypatch.setattr(media_audio, "_DELIVERY_LOGGED", set())
    world = _World()
    for delivery in ({"style": "warm"}, {"style": "private words"}, {"style": "other words"}, {"mood": "x"}, {"speed": "fast"},
                     {"pace": "zigzag", "style": "round", "mood": "x"}):
        await world.say(delivery=delivery)
    assert [r.getMessage().split(" — ")[0] for r in caplog.records] == [
        "event=delivery_ignored names=style others=False", "event=delivery_ignored names=- others=True",
        "event=delivery_ignored names=speed others=False", "event=delivery_ignored names=style,pace others=True"]


@pytest.mark.parametrize("wrong, error", [
    ({"on_usage": None}, TypeError), ({"max_bytes": 0}, ValueError), ({"max_bytes": -1}, ValueError),
    ({"max_bytes": True}, ValueError), ({"max_bytes": float("inf")}, ValueError), ({"max_bytes": None}, ValueError),
    ({"local_model": ""}, ValueError), ({"tts_model": ""}, ValueError), ({"cloud_stt": "openai"}, ValueError),
    ({"cloud_tts": ("nowhere",)}, ValueError)], ids=repr)
def test_a_gate_that_could_not_do_its_work_is_not_built(wrong, error):
    with pytest.raises(error):
        _World().gate(**wrong)


@pytest.mark.parametrize("company", ["", "  ", None], ids=repr)
async def test_a_company_is_required(company):
    world = _World()
    with pytest.raises(ValueError):
        await world.hear(company=company)
    with pytest.raises(ValueError):
        await world.say(company=company)
    assert world.calls == [] and world.usage == []


async def test_a_limit_of_one_byte_is_a_limit():
    assert (await _World().hear(b"x", max_bytes=1)).text == "bom dia"
    assert (await _World().hear(b"xy", max_bytes=1)).refusal == "too_large"


@pytest.mark.parametrize("counts, reported", [((0, 0), False), ((3, 0), True), ((0, 3), True), ((3, 3), True)])
def test_a_zero_that_nobody_counted_is_not_a_free_call(counts, reported):
    plain = MediaUsage(kind="stt", company="acme", person="", tier="local:small", chars=4)
    assert (plain.tokens_in, plain.tokens_out, plain.session, plain.tokens_reported) == (0, 0, "", False)
    usage = MediaUsage(kind="vision", company="acme", person="", tier="local:eye", chars=4, tokens_in=counts[0],
                       tokens_out=counts[1])
    assert usage.tokens_reported is reported


async def test_no_ledger_is_something_a_host_says():
    assert await _World().gate(on_usage=unmetered).transcribe(
        company="acme", person="", audio=b"note", mime="") == Heard(text="bom dia")


def test_what_was_said_is_not_in_a_repr():
    assert "bom dia" not in repr(Heard(text="bom dia"))


async def test_the_default_chains_are_the_packages_own():
    """No double: the chains are built, and not asked anything."""
    gate = AudioGate(cloud_allowed=_World().cloud_allowed, on_usage=unmetered, local_url="", local_model="",
                     tts_url="", tts_model="", voices=BOOK, max_bytes=10)
    assert gate._make_transcriber(VoxConfig(transcribe_tiers=_stt(None))).name == "local:small"
    assert gate._make_synthesizer(VoxConfig(
        synthesize_tiers=_tts(None, local_url="http://localhost:1/v1"))).name == "local:chorus"

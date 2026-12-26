"""
cogno_vox.media.audio — a voice note in, a spoken reply out, for one company at a time.

Both directions follow the same order: the company's choice first, when it is a cloud engine the plan includes
and the company's own key can pay for; then the self-hosted engine, when the deployment runs one. Cost decides
and not the plan alone: a self-hosted engine costs nothing per call, so every plan may use it, and a cloud
engine is a bill, so only a plan that includes it may.

An address that is ``""`` means the deployment runs no such engine, and the tier is then ABSENT. A tier that is
there and cannot answer turns every voice note into a failed call; one that is absent lets the gate say, before
any call, that there is nothing to run (:data:`~cogno_vox.media.types.NOT_IN_PLAN`,
:data:`~cogno_vox.media.types.NOT_CONFIGURED`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Collection, Mapping, Optional, Union

from cogno_vox.adapters import filename_for_mime
from cogno_vox.delivery import sanitize_delivery
from cogno_vox.factory import create_synthesizer, create_transcriber
from cogno_vox.failure import failure_status
from cogno_vox.media.choice import (
    LOCAL_NAMES,
    cloud_tier_url,
    company_of,
    floor,
    ledger,
    offered,
    positive,
    report,
    split_choice,
    tier_of,
)
from cogno_vox.media.types import (
    KIND_STT,
    KIND_TTS,
    NOT_CONFIGURED,
    NOT_IN_PLAN,
    TOO_LARGE,
    CloudAllowed,
    KeyFor,
    MediaUsage,
    OnUsage,
    Routing,
)
from cogno_vox.types import DeliveryProfile, TierConfig, VoxConfig

log = logging.getLogger(__name__)

#: What a :class:`DeliveryProfile` can hold, for the log line about what it could not.
_DELIVERY_NAMES = ("style", "pace", "energy", "instructions", "speed")
#: The shapes of a rejected delivery this process already logged. The key is names of the tuple above and
#: whether something else was there, so it cannot grow past a few dozen.
_DELIVERY_LOGGED: "set[tuple[tuple[str, ...], bool]]" = set()


# ── which voice ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class VoiceBook:
    """The voices a host uses. A voice name belongs to ONE engine: the self-hosted one is asked for by language
    (:meth:`for_language`), a cloud one by name of provider (:meth:`for_provider`), and neither is ever given
    the other's.

    Args:
        by_language: ISO-639-1 language → the self-hosted engine's voice for it.
        masculine: the same, for a masculine persona. A language may be missing here.
        default: the voice when the language is not in ``by_language``.
        default_language: the language ``default`` speaks, to find its masculine twin.
        cloud: provider → gender → voice.
    """

    by_language: "Mapping[str, str]"
    default: str
    masculine: "Mapping[str, str]" = field(default_factory=dict)
    default_language: str = ""
    cloud: "Mapping[str, Mapping[str, str]]" = field(default_factory=dict)

    def for_language(self, language: str, gender: str = "") -> str:
        """The self-hosted voice for ``language`` (``"pt-BR"`` reads as ``"pt"``), so that a text is not read
        with another language's phonemes. Language comes before gender: a language with no masculine voice
        keeps the one it has. With no known language there is nothing to keep, and a masculine persona gets
        the masculine voice of ``default_language``."""
        key = (language or "").split("-", 1)[0].strip().lower()
        if _is_masculine(gender):
            if self.masculine.get(key):
                return self.masculine[key]
            if key not in self.by_language:
                return self.masculine.get(self.default_language, self.default)
        return self.by_language.get(key, self.default)

    def for_provider(self, provider: str, language: str = "", gender: str = "") -> str:
        """The voice name to hand ``provider``, or ``""`` for its own default. A provider that is not in
        ``cloud`` gets ``""``: a voice of another engine is ignored by it at best, and at worst fails the
        call."""
        name = (provider or "").strip().lower()
        if name in LOCAL_NAMES:
            return self.for_language(language, gender)
        return self.cloud.get(name, {}).get((gender or "").strip().lower(), "")


def _is_masculine(gender: str) -> bool:
    return (gender or "").strip().lower() == "masculine"


@dataclass(frozen=True)
class ExpressiveTier:
    """A self-hosted engine that can voice a cue (a laugh, a sigh), and is slow. It is used only for a company
    that chose it, and only in a turn that has a cue; every other turn takes the ordinary engine.

    ``provider`` is the name it has in a choice (``"dia"`` in ``"dia:<model>"``), ``dialect`` the tags it reads
    (see :class:`~cogno_vox.types.TierConfig`). It has one voice, so a persona's gender does not reach it. The
    ``response_format`` is asked of the engine itself: nothing after it converts the clip."""

    provider: str
    model: str
    url: str
    timeout_s: float
    dialect: str
    response_format: str = "opus"


# ── which engines ────────────────────────────────────────────────────────────────────────────


def build_stt_config(choice: object, *, local_url: str, local_model: str, key: str = "",
                     cloud: "Collection[str]" = ()) -> VoxConfig:
    """The speech-to-text chain of a company: its cloud choice, then the self-hosted engine.

    A ``"local:<model>"`` choice changes the model of the self-hosted tier. A cloud choice is used only with a
    ``key`` and from the providers in ``cloud``; without one it is not an error, and the self-hosted tier
    answers."""
    names = offered(cloud)
    tiers: "list[TierConfig]" = []
    picked = split_choice(choice)
    if picked:
        provider, model = picked
        if provider in LOCAL_NAMES:
            local_model = model or local_model
        elif key and provider in names:
            tiers.append(TierConfig(provider=provider, model=model, base_url=cloud_tier_url(provider),
                                    api_key=key))
    if local_url:
        tiers.append(TierConfig(provider="local", model=local_model, base_url=local_url))
    return VoxConfig(transcribe_tiers=tuple(tiers))


def build_tts_config(choice: object, *, local_url: str, local_model: str, voices: VoiceBook, key: str = "",
                     cloud: "Collection[str]" = (), voice: str = "", audio_format: str = "opus",
                     expressive: "Optional[ExpressiveTier]" = None, with_cue: bool = False,
                     delivery_dialects: "Optional[Mapping[str, str]]" = None,
                     language: str = "", gender: str = "") -> VoxConfig:
    """The text-to-speech chain of a company, by the rules of :func:`build_stt_config`.

    Every tier is given a voice of its OWN engine, so a persona keeps its gender after a failover; ``voice``
    set by an operator wins on all of them. A choice of the ``expressive`` engine puts it first only when
    ``with_cue`` is true. ``delivery_dialects`` maps ``"provider:model"`` to how that model takes a delivery
    profile; a model that is not in it is not given one."""
    names = offered(cloud)
    tiers: "list[TierConfig]" = []
    picked = split_choice(choice)
    if picked:
        provider, model = picked
        if provider in LOCAL_NAMES:
            local_model = model or local_model
        elif expressive is not None and provider == expressive.provider:
            if with_cue and expressive.url:
                if gender:
                    log.warning("event=voice_gender_not_honoured engine=expressive — it has one voice")
                tiers.append(TierConfig(provider=provider, model=model or expressive.model,
                                        base_url=expressive.url, response_format=expressive.response_format,
                                        timeout=expressive.timeout_s, emotion_dialect=expressive.dialect))
        elif key and provider in names:
            cloud_voice = voice or voices.for_provider(provider, language, gender)
            if gender and not cloud_voice:
                log.warning("event=voice_gender_not_honoured engine=%s — no voice of it in the voice book",
                            provider)
            tiers.append(TierConfig(provider=provider, model=model, base_url=cloud_tier_url(provider),
                                    api_key=key, voice=cloud_voice, response_format=audio_format,
                                    delivery_dialect=(delivery_dialects or {}).get(f"{provider}:{model}", "")))
    if local_url:
        tiers.append(TierConfig(provider="local", model=local_model, base_url=local_url,
                                voice=voice or voices.for_language(language, gender),
                                response_format=audio_format))
    return VoxConfig(synthesize_tiers=tuple(tiers))


# ── the gate ─────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Heard:
    """A voice note, read. Exactly one is set: ``text`` (possibly empty) is what was said; ``refusal`` is one of
    :data:`~cogno_vox.media.types.AUDIO_REFUSALS`, and nothing was called."""

    text: Optional[str] = field(default=None, repr=False)
    refusal: str = ""


class AudioGate:
    """The plan, the size, the engines and the ledger, behind the two calls a channel makes.

    Args:
        cloud_allowed: may this company's plan spend at a cloud provider? Only ``True`` is a yes.
        on_usage: the ledger. Required; :func:`~cogno_vox.media.types.unmetered` keeps none.
        local_url, local_model: the self-hosted speech-to-text engine. ``""`` when there is none.
        tts_url, tts_model: the self-hosted voice. ``""`` when there is none.
        voices: the voices of each engine.
        max_bytes: the largest voice note that is read.
        key_for: a company's API key for a provider. Without it no cloud engine is ever called.
        routing: a company's choices, under ``"stt"`` and ``"tts"``. Without it everybody gets the
            self-hosted engines.
        cloud_stt, cloud_tts: the providers this deployment offers, for each direction.
        voice_gender: the gender of a company's persona, for a caller that does not pass one.
        detect_language: the language of a text, for a caller that does not pass one.
        tts_voice: one voice for everything, set by an operator.
        audio_format: the container a reply is spoken in.
        expressive: the engine for a turn with a cue.
        delivery_dialects: see :func:`build_tts_config`.
        make_transcriber, make_synthesizer: what turns a config into a chain.

    What the host's own callables raise is raised to the caller, except where a method says otherwise.
    """

    def __init__(self, *, cloud_allowed: CloudAllowed, on_usage: OnUsage, local_url: str, local_model: str,
                 tts_url: str, tts_model: str, voices: VoiceBook, max_bytes: int,
                 key_for: "Optional[KeyFor]" = None, routing: "Optional[Routing]" = None,
                 cloud_stt: "Collection[str]" = (), cloud_tts: "Collection[str]" = (),
                 voice_gender: "Optional[Callable[[str], Awaitable[str]]]" = None,
                 detect_language: "Optional[Callable[[str], str]]" = None,
                 tts_voice: str = "", audio_format: str = "opus",
                 expressive: "Optional[ExpressiveTier]" = None,
                 delivery_dialects: "Optional[Mapping[str, str]]" = None,
                 make_transcriber: "Callable[[VoxConfig], Any]" = create_transcriber,
                 make_synthesizer: "Callable[[VoxConfig], Any]" = create_synthesizer) -> None:
        self._cloud_allowed = cloud_allowed
        self._on_usage = ledger(on_usage)
        self._local_url, self._local_model = floor("speech to text", local_url, local_model)
        self._tts_url, self._tts_model = floor("text to speech", tts_url, tts_model)
        self._voices = voices
        self._max_bytes = positive("max_bytes", max_bytes)
        self._key_for = key_for
        self._routing = routing
        self._cloud_stt, self._cloud_tts = offered(cloud_stt), offered(cloud_tts)
        self._voice_gender = voice_gender
        self._detect_language = detect_language
        self._tts_voice = tts_voice
        self._audio_format = audio_format
        self._expressive = expressive
        self._delivery_dialects = dict(delivery_dialects or {})
        self._make_transcriber = make_transcriber
        self._make_synthesizer = make_synthesizer

    async def transcribe(self, *, company: str, person: str, audio: bytes, mime: str,
                         session: str = "") -> Heard:
        """What a voice note says, or why nobody listened to it.

        An empty transcript is not reported to the ledger. Raises
        :class:`~cogno_vox.ports.TranscriptionError` when every engine failed."""
        cloud_ok = await self._cloud_allowed(company_of(company)) is True
        if len(audio) > self._max_bytes:
            return Heard(refusal=TOO_LARGE)
        choice, key = await self._choice(company, "stt", self._cloud_stt, cloud_ok)
        config = build_stt_config(choice, key=key, local_url=self._local_url, local_model=self._local_model,
                                  cloud=self._cloud_stt)
        if not config.transcribe_tiers:
            log.info("event=voice_note_refused reason=%s", NOT_CONFIGURED if cloud_ok else NOT_IN_PLAN)
            return Heard(refusal=NOT_CONFIGURED if cloud_ok else NOT_IN_PLAN)
        result = await self._make_transcriber(config).transcribe(audio, filename_for_mime(mime))
        transcript = getattr(result, "text", "") or ""
        if transcript:
            await report(self._on_usage, MediaUsage(
                kind=KIND_STT, company=company, person=person, session=session, chars=len(transcript),
                tier=tier_of(result, config.transcribe_tiers)))
        return Heard(text=transcript)

    async def synthesize(self, *, company: str, person: str, text: str, language: str = "", emotion: str = "",
                         gender: str = "",
                         delivery: "Optional[Union[DeliveryProfile, Mapping[str, object]]]" = None,
                         session: str = "") -> "Optional[tuple[bytes, str]]":
        """A reply as ``(audio, container)``, or ``None`` when it has to go as text: there was nothing to say,
        no engine to say it, or the engines failed.

        ``language`` picks the voice; when it is not given it is read from the text. ``gender`` is the persona's
        that wrote the reply. ``emotion`` is the turn's cue, and reaches only an engine that can voice it."""
        if not text:
            return None
        cloud_ok = await self._cloud_allowed(company_of(company)) is True
        choice, key = await self._choice(company, "tts", self._cloud_tts, cloud_ok)
        config = build_tts_config(
            choice, key=key, local_url=self._tts_url, local_model=self._tts_model, cloud=self._cloud_tts,
            voices=self._voices, voice=self._tts_voice, audio_format=self._audio_format,
            expressive=self._expressive, with_cue=bool(emotion), delivery_dialects=self._delivery_dialects,
            language=language or self._language_of(text), gender=gender or await self._gender_of(company))
        if not config.synthesize_tiers:
            return None
        try:
            # Each keyword only when it is set, so a chain that knows neither can still be handed in.
            extras: "dict[str, Any]" = {"emotion": emotion} if emotion else {}
            shape = _shape_of(delivery)
            if shape:
                extras["delivery"] = shape
            result = await self._make_synthesizer(config).synthesize(text, **extras)
        except Exception as exc:  # noqa: BLE001 — a reply that cannot be spoken is still sent, as text
            log.warning("event=speech_failed error=%s status=%s", type(exc).__name__, failure_status(exc))
            return None
        audio = getattr(result, "audio", b"")
        if not audio:
            return None
        await report(self._on_usage, MediaUsage(
            kind=KIND_TTS, company=company, person=person, session=session, chars=len(text),
            tier=tier_of(result, config.synthesize_tiers)))
        return audio, getattr(result, "fmt", "") or self._audio_format

    async def _choice(self, company: str, direction: str, cloud: "frozenset[str]",
                      cloud_ok: bool) -> "tuple[object, str]":
        """A company's choice for one direction and the key that pays for it. The key is asked for only when
        the plan allows it and the provider is one this deployment offers."""
        routing = await self._routing(company) if self._routing is not None else {}
        choice = (routing or {}).get(direction, "")
        picked = split_choice(choice)
        if cloud_ok and picked and picked[0] in cloud and self._key_for is not None:
            return choice, await self._key_for(company, picked[0])
        return choice, ""

    def _language_of(self, text: str) -> str:
        if self._detect_language is None:
            return ""
        try:
            return self._detect_language(text) or ""
        except Exception:  # noqa: BLE001 — an unknown language has a voice too: the default one
            return ""

    async def _gender_of(self, company: str) -> str:
        """The persona's gender from the host, when it can matter: a voice set by an operator wins over it."""
        if self._tts_voice or self._voice_gender is None:
            return ""
        try:
            return await self._voice_gender(company) or ""
        except Exception as exc:  # noqa: BLE001 — the reply is spoken all the same, in the language's voice
            log.warning("event=voice_gender_unread error=%s", type(exc).__name__)
            return ""


def _shape_of(delivery: "Optional[Union[DeliveryProfile, Mapping[str, object]]]") -> "Optional[DeliveryProfile]":
    """The delivery an engine can be told, and one line for each kind of thing that it cannot. Once per kind: a
    host that sends a word the engines do not know does it in every message, and the line names no value."""
    if not delivery:
        return None
    shape, dropped = sanitize_delivery(delivery if isinstance(delivery, DeliveryProfile) else dict(delivery))
    if dropped:
        named = {label.split("=", 1)[0] for label in dropped}
        known = tuple(name for name in _DELIVERY_NAMES if name in named)
        kind = (known, bool(named - set(known)))
        if kind not in _DELIVERY_LOGGED:
            _DELIVERY_LOGGED.add(kind)
            log.warning("event=delivery_ignored names=%s others=%s — logged once", ",".join(known) or "-",
                        kind[1])
    return shape

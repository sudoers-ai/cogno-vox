"""cogno_vox.media.types — what a gate reports, what it asks the host, and the codes it refuses with."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable, Mapping

#: The kinds of work a :class:`MediaUsage` is about.
KIND_STT = "stt"
KIND_TTS = "tts"
KIND_VISION = "vision"
MEDIA_KINDS: "frozenset[str]" = frozenset({KIND_STT, KIND_TTS, KIND_VISION})

#: The media is over the host's ``max_bytes``.
TOO_LARGE = "too_large"
#: Nothing free is configured, and the company's plan does not include a cloud engine: an upgrade.
NOT_IN_PLAN = "not_in_plan"
#: The plan includes a cloud engine and none can be called (no choice, no key): a setup step.
NOT_CONFIGURED = "not_configured"
#: Reading pictures is off for whoever answers this message.
DISABLED = "disabled"
#: The model answered that it will not or cannot describe the picture.
UNREADABLE = "unreadable"

#: The codes ``AudioGate.transcribe`` may refuse with.
AUDIO_REFUSALS: "frozenset[str]" = frozenset({TOO_LARGE, NOT_IN_PLAN, NOT_CONFIGURED})
#: The codes ``VisionGate.analyze`` may refuse with.
VISION_REFUSALS: "frozenset[str]" = AUDIO_REFUSALS | {DISABLED, UNREADABLE}


@dataclass(frozen=True)
class MediaUsage:
    """One call that was made, in the units a provider bills it by. The price is the host's.

    ``tier`` is the ``"<provider>:<model>"`` that did the work, by the name its engine gives itself; after a
    failover it is not the one that was chosen. ``chars`` counts the transcript, the text that was spoken, or the
    labelled description. The token counts are a vision model's; see :attr:`tokens_reported` before reading a zero.
    No text is carried."""

    kind: str
    company: str
    person: str
    tier: str
    chars: int
    session: str = ""
    tokens_in: int = 0
    tokens_out: int = 0

    @property
    def tokens_reported(self) -> bool:
        """``False`` when the server gave no count: the zeros are then unknown, not free."""
        return bool(self.tokens_in or self.tokens_out)


#: The host's ledger. What it raises is logged and never costs the message.
OnUsage = Callable[[MediaUsage], Awaitable[None]]
#: ``(company) -> may this company's plan spend at a cloud provider?`` Only a literal ``True`` is a yes.
CloudAllowed = Callable[[str], Awaitable[bool]]
#: ``(company, provider) -> the company's API key``, or ``""``.
KeyFor = Callable[[str, str], Awaitable[str]]
#: ``(company) -> its choices``: ``{"stt": "provider:model", "tts": …, "vision": …}``.
Routing = Callable[[str], Awaitable[Mapping[str, str]]]


async def unmetered(usage: MediaUsage) -> None:
    """The ``on_usage`` of a host that keeps no ledger. A gate has no default for it, because a call nobody
    counts is a bill nobody can explain: passing this one says it was meant."""

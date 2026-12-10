"""Thin adapters from a vox backend to a plain-callable seam a host can inject.

A channel layer that routes voice notes usually exposes two injection points typed as plain
callables, so it never has to import this library:

* an inbound transcriber ``Callable[[bytes, str], Awaitable[str]]`` — a voice note
  ``(audio_bytes, mime)`` becomes text;
* an outbound synthesizer ``Callable[[str], Awaitable[tuple[bytes, str]]]`` — a text reply
  becomes ``(audio_bytes, container_format)``.

``cogno-vox`` owns the actual STT/TTS (the fallback chains over the provider engines); these two
builders wrap a :class:`~cogno_vox.ports.TranscriberBackend` /
:class:`~cogno_vox.ports.SynthesizerBackend` so it satisfies those plain signatures. The glue is
deliberately typed in terms of ``bytes``/``str``/``tuple`` only: it carries no dependency on any
channel or gateway package, so a host wires it in without either side importing the other.
"""

from __future__ import annotations

from typing import Awaitable, Callable

from cogno_vox.ports import SynthesizerBackend, TranscriberBackend

# A text reply → (audio bytes, container format). The format is the string a channel stores
# alongside the bytes so the far side knows how to play them.
Synthesizer = Callable[[str], Awaitable[tuple[bytes, str]]]

# A voice note (audio bytes, mime) → transcribed text.
Transcriber = Callable[[bytes, str], Awaitable[str]]

# Map a channel MIME type → the filename hint a transcriber wants (some providers infer the
# codec from the extension). Conservative default: treat unknown audio as ogg/opus.
_MIME_TO_FILENAME = {
    "audio/ogg": "audio.ogg",
    "audio/opus": "audio.opus",
    "audio/mpeg": "audio.mp3",
    "audio/mp3": "audio.mp3",
    "audio/mp4": "audio.m4a",
    "audio/m4a": "audio.m4a",
    "audio/x-m4a": "audio.m4a",
    "audio/wav": "audio.wav",
    "audio/x-wav": "audio.wav",
    "audio/webm": "audio.webm",
    "audio/amr": "audio.amr",
    "audio/flac": "audio.flac",
}


def filename_for_mime(mime: str) -> str:
    """Map a channel MIME type to the filename hint a transcriber wants.

    Any parameters (e.g. ``; codecs=opus``) are dropped and the type is lower-cased; anything not
    in :data:`_MIME_TO_FILENAME` (the internal table) falls back to ``audio.ogg``. Exported under
    this public name so a caller need not reach into a private symbol across packages.
    """

    return _MIME_TO_FILENAME.get((mime or "").split(";", 1)[0].strip().lower(), "audio.ogg")


def build_transcriber(backend: TranscriberBackend) -> Transcriber:
    """Adapt a :class:`TranscriberBackend` to a plain ``(audio_bytes, mime) -> text`` callable.

    The caller hands ``(audio_bytes, mime)``; a backend wants ``(audio_bytes, filename)`` (it may
    infer the codec from the extension), so we map the MIME to a filename hint. Pass the result
    into a channel's inbound-transcriber seam to turn voice notes into text turns.
    """

    async def transcribe(audio: bytes, mime: str) -> str:
        return await backend.transcribe(audio, filename_for_mime(mime))

    return transcribe


def build_synthesizer(backend: SynthesizerBackend, *, audio_format: str = "opus") -> Synthesizer:
    """Adapt a :class:`SynthesizerBackend` to a plain ``text -> (audio_bytes, format)`` callable.

    Returns ``(audio_bytes, audio_format)`` so a channel can carry the bytes with the container
    they are in. ``audio_format`` is the container the backend produces (caller-declared; the
    OpenAI-compatible default is opus). Pass the result into a channel's outbound-synthesizer seam.
    """

    async def synthesize(text: str) -> tuple[bytes, str]:
        return await backend.synthesize(text), audio_format

    return synthesize

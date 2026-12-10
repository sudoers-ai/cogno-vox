"""Plain-callable adapters: MIME→filename mapping, and the two builder wrappers.

No provider SDK needed: the backends are duck-typed protocols, so fakes suffice.
"""

from __future__ import annotations

import pytest

import cogno_vox
from cogno_vox import build_synthesizer, build_transcriber, filename_for_mime


class FakeTranscriberBackend:
    def __init__(self) -> None:
        self.seen: list[tuple[bytes, str]] = []

    @property
    def name(self) -> str:
        return "fake-stt"

    async def transcribe(self, audio: bytes, filename: str = "audio.ogg") -> str:
        self.seen.append((audio, filename))
        return "transcribed text"


class FakeSynthesizerBackend:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.seen: list[str] = []

    @property
    def name(self) -> str:
        return "fake-tts"

    async def synthesize(self, text: str) -> bytes:
        if self.fail:
            raise RuntimeError("tts down")
        self.seen.append(text)
        return b"audio:" + text.encode()


@pytest.mark.parametrize("mime,expected", [
    ("audio/ogg", "audio.ogg"),
    ("audio/mpeg", "audio.mp3"),
    ("audio/x-m4a", "audio.m4a"),
    ("audio/ogg; codecs=opus", "audio.ogg"),
    ("application/unknown", "audio.ogg"),   # conservative default
    ("", "audio.ogg"),
])
def test_filename_for_mime_maps_mime(mime, expected):
    assert filename_for_mime(mime) == expected


def test_filename_for_mime_is_public():
    # A public lib must not force callers to import a private name across repos.
    assert "filename_for_mime" in cogno_vox.__all__
    assert cogno_vox.filename_for_mime is filename_for_mime


async def test_build_transcriber_maps_mime_to_filename():
    backend = FakeTranscriberBackend()
    transcribe = build_transcriber(backend)
    out = await transcribe(b"voice-bytes", "audio/mpeg")
    assert out == "transcribed text"
    assert backend.seen == [(b"voice-bytes", "audio.mp3")]   # mime → filename hint


async def test_build_synthesizer_returns_audio_and_format():
    backend = FakeSynthesizerBackend()
    synth = build_synthesizer(backend, audio_format="opus")
    audio, fmt = await synth("hello there")
    assert audio == b"audio:" + "hello there".encode()
    assert fmt == "opus"
    assert backend.seen == ["hello there"]


async def test_build_synthesizer_default_format_is_opus():
    synth = build_synthesizer(FakeSynthesizerBackend())
    _, fmt = await synth("sample text")
    assert fmt == "opus"


async def test_build_synthesizer_propagates_backend_failure():
    synth = build_synthesizer(FakeSynthesizerBackend(fail=True))
    with pytest.raises(RuntimeError):
        await synth("sample text")

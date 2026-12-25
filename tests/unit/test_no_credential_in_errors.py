"""No failed provider call reports the API key it was made with: not in a log record, not in an
exception that reaches the caller, not in a returned value or a metric.

An HTTP client's own exception may quote the request it could not make. So the failure here is the
CLIENT's: the real ``httpx.AsyncClient`` over its real transport and connection pool, with only the
network under them replaced by an in-process stream. A test double that raises an error of its own
could only show the text its author thought of.

Every case drives one provider with a planted key the client refuses, and looks for the middle of that
key on every surface a handler or a caller can print. Controls keep the absence honest: the call must
have failed, by the client's hand, with the class that says so; a good key over the same rig answers;
and the check itself must see a planted value on each surface.
"""

from __future__ import annotations

import logging
import sys
import traceback
import types

import httpcore
import httpx
import pytest

from cogno_vox import (
    BedrockTranscriber,
    ElevenLabsSynthesizer,
    FallbackSynthesizer,
    FallbackTranscriber,
    GeminiSynthesizer,
    GeminiTranscriber,
    GrokSynthesizer,
    OpenAICompatSynthesizer,
    OpenAICompatTranscriber,
    SynthesisError,
    TierConfig,
    TranscriptionError,
    VisionError,
)
from cogno_vox.vision import (
    AnthropicVisionAnalyzer,
    FallbackVisionAnalyzer,
    OpenAICompatVisionAnalyzer,
)

_REAL_ASYNC_CLIENT = httpx.AsyncClient

#: Planted, never a real credential. ``MIDDLE`` is what a leak would show, whatever surrounds it.
MIDDLE = "PLANTEDqZr4w9Jm2TbHn8sYd"

#: A key no header can carry, and the class of the failure it ends in.
UNUSABLE = {
    "line break inside": (f"key-{MIDDLE}\n{MIDDLE}-tail", "LocalProtocolError"),
    "line break at the end": (f"key-{MIDDLE}-tail\n", "LocalProtocolError"),
    "carriage return": (f"key-{MIDDLE}\r\n-tail", "LocalProtocolError"),
    "control character": (f"key-{MIDDLE}\x00-tail", "LocalProtocolError"),
    "typographic quote": (f"\u201ckey-{MIDDLE}\u201d", "UnicodeEncodeError"),
}

#: The loggers whose lines this package can answer for: its own, and the failover kernel it feeds.
LOGGERS = ("cogno_vox", "cogno_homeo")


@pytest.fixture
def wire(monkeypatch):
    """Real client, real transport, real pool; the socket is an in-process stream that always gives the
    same answer. Returns the function that sets it."""
    state = {"status": b"200 OK", "body": b"{}"}

    def factory(*args, **kwargs):
        body = state["body"]
        answer = (b"HTTP/1.1 " + state["status"] + b"\r\ncontent-type: application/json\r\n"
                  b"content-length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        transport = httpx.AsyncHTTPTransport()
        transport._pool._network_backend = httpcore.AsyncMockBackend([answer])
        kwargs["transport"] = transport
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)

    def set_answer(body: bytes, status: bytes = b"200 OK") -> None:
        state.update(status=status, body=body)

    return set_answer


@pytest.fixture
def lines(caplog):
    for name in LOGGERS:
        caplog.set_level(logging.DEBUG, logger=name)
    return caplog


# ── the check ─────────────────────────────────────────────────────────────────

def _record_surfaces(record: logging.LogRecord) -> str:
    """Everything a handler can print of a record, the traceback included."""
    trace = "".join(traceback.format_exception(*record.exc_info)) if record.exc_info else ""
    return "\n".join((record.getMessage(), repr(record.args), record.exc_text or "", trace))


def _raised_surfaces(exc: BaseException) -> str:
    """Everything a caller can print of an exception: its text, its arguments, its traceback with the
    chain Python prints under it."""
    trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return "\n".join((str(exc), repr(exc), repr(exc.args), trace))


def _assert_clean(*texts: str) -> None:
    for text in texts:
        assert MIDDLE not in text


def _failures(caplog) -> list[str]:
    """The lines that report a tier that failed, by their ``error=<class> status=<code|none>``."""
    return [r.getMessage() for r in caplog.records
            if r.name.startswith("cogno_vox") and " error=" in r.getMessage()
            and " status=" in r.getMessage()]


# ── the providers ─────────────────────────────────────────────────────────────

STT = {
    "openai-compatible": lambda key: OpenAICompatTranscriber("https://stt.invalid/v1", "m", api_key=key),
    "gemini": lambda key: GeminiTranscriber(key),
}
TTS = {
    "openai-compatible": lambda key: OpenAICompatSynthesizer("https://tts.invalid/v1", "m", api_key=key),
    "grok": lambda key: GrokSynthesizer(key),
    "elevenlabs": lambda key: ElevenLabsSynthesizer(key),
    "gemini": lambda key: GeminiSynthesizer(key),
}
VISION = {
    "openai-compatible": lambda key: OpenAICompatVisionAnalyzer(
        TierConfig(provider="openai", model="m", base_url="https://eye.invalid/v1", api_key=key)),
    "anthropic": lambda key: AnthropicVisionAnalyzer(
        TierConfig(provider="anthropic", model="m", api_key=key)),
}
#: provider → (one call to its backend, what a failed call answers)
BACKENDS = {
    **{f"stt {n}": (lambda key, b=b: b(key).transcribe(b"OGG", "a.ogg"), "") for n, b in STT.items()},
    **{f"tts {n}": (lambda key, b=b: b(key).synthesize("oi"), b"") for n, b in TTS.items()},
    **{f"vision {n}": (lambda key, b=b: b(key).analyze(b"\x89PNG", "a.png"), None)
       for n, b in VISION.items()},
}


@pytest.mark.parametrize("shape", list(UNUSABLE))
@pytest.mark.parametrize("provider", list(BACKENDS))
async def test_a_failed_tier_reports_the_class_and_never_the_key(wire, lines, provider, shape):
    key, cls = UNUSABLE[shape]
    call, nothing = BACKENDS[provider]
    assert await call(key) == nothing
    (line,) = _failures(lines)
    assert line.endswith(f"error={cls} status=none")
    _assert_clean(*map(_record_surfaces, lines.records))


GOOD = {
    "stt openai-compatible": b'{"text":"bom dia"}',
    "stt gemini": b'{"candidates":[{"content":{"parts":[{"text":"bom dia"}]}}]}',
    "tts openai-compatible": b"AUDIO",
    "tts grok": b"AUDIO",
    "tts elevenlabs": b"AUDIO",
    "vision openai-compatible": b'{"choices":[{"message":{"content":"um gato"}}]}',
    "vision anthropic": b'{"content":[{"type":"text","text":"um gato"}]}',
}


@pytest.mark.parametrize("provider", list(GOOD))
async def test_the_same_rig_answers_a_key_a_header_can_carry(wire, lines, provider):
    """Control: what failed above is the key, not the rig."""
    wire(GOOD[provider])
    call, nothing = BACKENDS[provider]
    assert await call(f"key-{MIDDLE}-tail") not in (nothing, None)
    assert _failures(lines) == []


@pytest.mark.parametrize("provider", [p for p in BACKENDS if not p.startswith("vision")])
async def test_a_refused_call_names_the_status_and_not_the_body(wire, lines, provider):
    wire(f'{{"error":"bad key {MIDDLE}"}}'.encode(), b"401 Unauthorized")
    call, nothing = BACKENDS[provider]
    assert await call("key-plain") == nothing
    (line,) = _failures(lines)
    assert line.endswith("error=HTTPStatusError status=401")
    _assert_clean(*map(_record_surfaces, lines.records))


async def test_the_aws_sdk_error_goes_by_its_class_and_status(monkeypatch, lines):
    """boto3 is an optional extra, so its error is built here in the shape botocore gives it: the text
    in the message, the status in a ``dict`` named ``response``."""
    class AccessDeniedException(Exception):
        response = {"Error": {"Message": MIDDLE}, "ResponseMetadata": {"HTTPStatusCode": 403}}

    class Client:
        def converse(self, **_kwargs):
            raise AccessDeniedException(f"refused for {MIDDLE}")

    config = types.ModuleType("botocore.config")
    config.Config = lambda **_kwargs: None                                   # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *_a, **_k: Client()))
    monkeypatch.setitem(sys.modules, "botocore", types.ModuleType("botocore"))
    monkeypatch.setitem(sys.modules, "botocore.config", config)

    assert await BedrockTranscriber().transcribe(b"OGG", "a.ogg") == ""
    (line,) = _failures(lines)
    assert line.endswith("error=AccessDeniedException status=403")
    _assert_clean(*map(_record_surfaces, lines.records))


# ── the chains: every tier failed, and what goes up is ours ───────────────────

class _Metrics:
    def __init__(self) -> None:
        self.attempts: list = []

    def record(self, attempt) -> None:
        self.attempts.append(attempt)


class _Raises:
    """A tier that breaks its port by raising: the exception is the client's, from a real call."""

    name = "custom:m"
    fmt = "opus"

    def __init__(self, key: str) -> None:
        self._key = key

    async def _call(self, *_args, **_kwargs):
        async with httpx.AsyncClient() as client:
            await client.post("https://x.invalid", headers={"Authorization": f"Bearer {self._key}"})

    transcribe = synthesize = analyze = _call


CHAINS = {
    "stt": (lambda tiers, sink: FallbackTranscriber(tiers, metrics=sink).transcribe(b"OGG", "a.ogg"),
            TranscriptionError),
    "tts": (lambda tiers, sink: FallbackSynthesizer(tiers, metrics=sink).synthesize("oi"),
            SynthesisError),
    "vision": (lambda tiers, sink: FallbackVisionAnalyzer(tiers).analyze(b"\x89PNG", "a.png"),
               VisionError),
}
TIERS = {"stt": STT, "tts": TTS, "vision": VISION}


@pytest.mark.parametrize("shape", list(UNUSABLE))
@pytest.mark.parametrize("kind", list(CHAINS))
async def test_a_chain_whose_tiers_all_failed_raises_without_the_key(wire, lines, kind, shape):
    key, cls = UNUSABLE[shape]
    run, error = CHAINS[kind]
    metrics = _Metrics()
    with pytest.raises(error) as failed:
        await run([build(key) for build in TIERS[kind].values()], metrics)
    assert len(_failures(lines)) == len(TIERS[kind])
    _assert_clean(_raised_surfaces(failed.value), *(repr(a) for a in metrics.attempts),
                  *map(_record_surfaces, lines.records))


@pytest.mark.parametrize("shape", list(UNUSABLE))
@pytest.mark.parametrize("kind", list(CHAINS))
async def test_a_tier_that_raises_is_named_by_its_class(wire, lines, kind, shape):
    """The library's own error, on the raise, in the metric and in the kernel's trace."""
    key, cls = UNUSABLE[shape]
    run, error = CHAINS[kind]
    metrics = _Metrics()
    with pytest.raises(error) as failed:
        await run([_Raises(key)], metrics)
    assert str(failed.value).endswith(f"custom:m: {cls}")
    (line,) = _failures(lines)
    assert line.endswith(f"error={cls} status=none")
    assert [a.error for a in metrics.attempts] == ([] if kind == "vision" else [f"custom:m: {cls}"])
    _assert_clean(_raised_surfaces(failed.value), *(repr(a) for a in metrics.attempts),
                  *map(_record_surfaces, lines.records))


async def test_a_tier_that_raises_still_fails_over(wire, stub_transcriber, stub_synthesizer):
    broken = _Raises(f"key-{MIDDLE}\n")
    heard = await FallbackTranscriber([broken, stub_transcriber("ok:m", "oi")]).transcribe(b"OGG", "a.ogg")
    said = await FallbackSynthesizer([broken, stub_synthesizer("ok:m", b"AUDIO")]).synthesize("oi")
    assert (heard.text, heard.tier, said.audio, said.tier) == ("oi", "ok:m", b"AUDIO", "ok:m")


# ── the failures that are not a call ──────────────────────────────────────────

def test_a_pdf_that_cannot_be_rendered_says_what_the_renderer_raised(lines):
    pytest.importorskip("pypdfium2")
    from cogno_vox.vision import _prepare_vision_media
    with pytest.raises(VisionError) as failed:
        _prepare_vision_media(b"%PDF-1.7 " + MIDDLE.encode(), "a.pdf")
    assert str(failed.value).endswith(": PdfiumError")
    assert "event=pdf_render_failed error=PdfiumError" in [r.getMessage() for r in lines.records]
    _assert_clean(_raised_surfaces(failed.value), *map(_record_surfaces, lines.records))


def test_a_missing_pdf_renderer_says_its_name(monkeypatch, lines):
    """The chain names a failed tier by its class, so the dependency is named by this line."""
    from cogno_vox.vision import _prepare_vision_media
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    with pytest.raises(VisionError, match="pypdfium2"):
        _prepare_vision_media(b"%PDF-1.7", "a.pdf")
    (line,) = [r.getMessage() for r in lines.records]
    assert line.startswith("event=pdf_render_unavailable missing=pypdfium2")


@pytest.mark.parametrize("convert", ["pcm_to_opus", "wav_to_opus"])
def test_an_encoder_that_breaks_goes_by_its_class(monkeypatch, lines, convert):
    from cogno_vox import audio_utils

    def run(*_args, **_kwargs):
        raise OSError(f"cannot spawn {MIDDLE}")

    monkeypatch.setattr(audio_utils.subprocess, "run", run)
    getattr(audio_utils, convert)(b"AUDIO")
    (line,) = [r.getMessage() for r in lines.records]
    assert line.endswith("conversion error: OSError")


def test_the_speech_server_answers_500_with_the_class(lines):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cogno_vox.dia_server import create_app

    class Engine:
        sample_rate = 44100

        def generate(self, text):
            raise RuntimeError(f"cannot voice {text!r}")

    answer = TestClient(create_app(Engine())).post("/v1/audio/speech", json={"input": MIDDLE})
    assert (answer.status_code, answer.json()) == (500, {"detail": "generation failed: RuntimeError"})
    assert "event=dia_generate_failed error=RuntimeError" in [r.getMessage() for r in lines.records]
    _assert_clean(*map(_record_surfaces, lines.records))


# ── the helper, and the check itself ──────────────────────────────────────────

@pytest.mark.parametrize("response,said", [
    (types.SimpleNamespace(status_code=503), "503"),
    (types.SimpleNamespace(status_code=MIDDLE), "none"),
    (types.SimpleNamespace(status_code=True), "none"),
    ({"ResponseMetadata": {"HTTPStatusCode": 429}}, "429"),
    ({"ResponseMetadata": {"HTTPStatusCode": MIDDLE}}, "none"),
    ({"ResponseMetadata": MIDDLE}, "none"),
    ({}, "none"),
    (None, "none"),
], ids=["httpx", "text", "boolean", "aws", "aws text", "aws malformed", "aws empty", "absent"])
def test_a_status_is_an_integer_or_it_is_none(response, said):
    from cogno_vox.failure import failure_status, failure_text
    exc = RuntimeError(MIDDLE)
    exc.response = response                                                  # type: ignore[attr-defined]
    assert failure_status(exc) == said
    assert failure_text(exc) == ("RuntimeError" if said == "none" else f"RuntimeError (HTTP {said})")


def test_the_check_sees_a_planted_key(caplog):
    """Control: each surface the assertions above read is one a leak would show on."""
    log = logging.getLogger("cogno_vox.planted")
    with caplog.at_level(logging.DEBUG, logger="cogno_vox"):
        log.warning("failed: %s", f"b'Bearer {MIDDLE}'")
        try:
            raise ValueError(MIDDLE)
        except ValueError:
            log.warning("failed", exc_info=True)
        log.warning("failed %s", types.SimpleNamespace(key=MIDDLE))
    assert [MIDDLE in _record_surfaces(r) for r in caplog.records] == [True, True, True]

    def chained(cut: bool) -> BaseException:
        try:
            try:
                raise ValueError(MIDDLE)
            except ValueError as inner:
                if cut:
                    raise RuntimeError("call failed") from None
                raise RuntimeError("call failed") from inner
        except RuntimeError as outer:
            return outer

    assert MIDDLE in _raised_surfaces(chained(cut=False))
    assert MIDDLE not in _raised_surfaces(chained(cut=True))

# cogno-vox

**Voice/audio I/O edge for the [Cogno](https://github.com/sudoers-ai/cogno-anima) cognitive pipeline** — speech-to-text in, text-to-speech out, behind provider-agnostic fallback chains.

`cogno-vox` is the *mouth and ears* of Cogno. Where [`cogno-anima`](https://github.com/sudoers-ai/cogno-anima) is the *mind* (pure cognition) and [`cogno-engram`](https://github.com/sudoers-ai/cogno-engram) is the *memory* (persistence substrate), `cogno-vox` is the **transport edge** that sits on the two boundaries of the pipeline:

```
gateway ──▶ [vox STT] ──▶ cogno-anima (NOUMENO…SUPEREGO) ──▶ [vox TTS] ──▶ gateway
             audio→text                                        text→audio
```

It is the most decoupled of the libraries: the core imports **neither** `cogno-anima` **nor** `cogno-engram` — it converts audio ⇆ text, and holds the policy of the spoken reply: whether to speak, from two flags the host passes, and with which cue and shape, from the finished turn (read by attribute).

> Status: **alpha** — core (ports + OpenAI-compatible backends + fallback chains) and the unit suite are in place.

## Three capability-scoped ports

Like `cogno-anima`'s `LLMBackend`/`Embedder` and `cogno-engram`'s three ports, each direction is a structurally-typed `Protocol` with its own fallback chain (try tier 1→N, first non-empty wins, all-fail → raises):

| Port | Async method | Reference backends |
| --- | --- | --- |
| `TranscriberBackend` (STT) | `transcribe(audio, filename) -> str` | OpenAI-compatible (faster-whisper-server / Groq / OpenAI), Gemini multimodal, Bedrock/Voxtral |
| `SynthesizerBackend` (TTS) | `synthesize(text) -> bytes` | OpenAI-compatible (Kokoro / OpenAI), Grok, ElevenLabs, Gemini |
| `VisionAnalyzerPort` (Vision) | `analyze(media_bytes, mime_type) -> VisionAnalysisResult` | Qwen2.5-VL (local/vLLM), Moondream2, GOT-OCR2.0, Gemini / GPT-4o Vision |
| `DeliveryAwareBackend` (TTS, **optional**) | `synthesize_shaped(text, delivery) -> bytes` | OpenAI-compatible (`instructions`), ElevenLabs (`voice_settings`) |

`OpenAICompat*` covers any `/v1/audio/transcriptions` or `/v1/audio/speech` server — local or cloud differ only by `base_url`/`api_key`, no SDK needed (just `httpx`).

## PDF text layer — an untrusted file, read in a sandbox

`PdfTextExtractor` turns an uploaded PDF into pages of text for a document index (it satisfies
`cogno_engram.documents.TextExtractor` **structurally** — neither library imports the other).
Install the parser alone with `pip install "cogno-vox[pdf]"` (only `pypdfium2`; none of the
`vision` extra's opencv/numpy).

```python
from cogno_vox import PdfTextExtractor

pdf = PdfTextExtractor()                        # raises ImportError at wiring time without pypdfium2
text = await pdf.extract(data, media_type="application/pdf",
                         max_bytes=10 * 1024 * 1024, max_pages=300, timeout_s=60)
# text.pages[i].number / .text ; text.outline[j].level / .title / .page  (bookmarks)
```

The file is treated as hostile: the byte ceiling and the PDF header are checked **before** a
worker exists; the worker is a separate process (`python -E -c`, empty directory, no inherited
environment) killed at `timeout_s` and carrying its own CPU limit; inside it every descriptor
above stdio is closed and the descriptor limit is 3 — **no socket, no file** can be opened, by
Python or by the native parser — with an address-space cap and no fork; the page count is read
from the page tree and refused over `max_pages` before any page is read; only the text layer is
read (no forms/JavaScript, attachments, links or rendering). Failures raise `PdfExtractionError`
with one of five reasons: `no_text` (a scanned PDF — OCR is not included), `over_limit`,
`encrypted`, `invalid`, `timeout`. `await pdf.selfcheck()` reports, from inside the sandbox,
what it refuses.

## Voice over music

`cogno_vox.mixing` puts a synthesized voice over a music track, joins clips and runs a filter over a voice. It
uses `ffmpeg` and `ffprobe` from `PATH`; bytes go in and bytes come out.

```python
import asyncio
import io
import math
import struct
import tempfile
import wave

from cogno_vox.mixing import MixLevels, join_clips, mix_music


def tone(seconds, hertz, rate=16000):
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(b"".join(struct.pack("<h", int(9000 * math.sin(2 * math.pi * hertz * i / rate)))
                                  for i in range(int(seconds * rate))))
    return out.getvalue()


async def main():
    voice = await join_clips([tone(1, 400), tone(1, 500)], "wav", gap_s=1, sample_rate=16000, timeout_s=30)
    with tempfile.NamedTemporaryFile(suffix=".wav") as music:
        music.write(tone(2, 150))
        music.flush()
        levels = MixLevels(full=1, bed=0.5, voice_gain=1, fade_in_s=1, duck_s=1, rise_s=1, fade_out_s=1)
        return await mix_music(voice, "wav", music.name, intro_s=4, outro_s=4, levels=levels, timeout_s=30)


out = asyncio.run(main())
print(out.mixed, out.seconds, out.reason)      # True 11.0
```

The numbers above are there to run, not to be copied: `MixLevels` has no default because the library has no
sound of its own.

| Function | When it cannot do the work |
| --- | --- |
| `mix_music(...) -> Mixed` | the voice comes back unchanged, `mixed=False` and a `reason` |
| `apply_voice_filter(...) -> Filtered` | the voice comes back unchanged, `applied=False` and a `reason` |
| `join_clips(...) -> bytes` | raises `JoinError`, with a `reason` and, for a clip that cannot be read, its `index`: some of the clips are not the clip |
| `probe_seconds(...) -> float \| None` | `None` |

The reasons are `MIX_REASONS`: `no_tool`, `timeout`, `over_limit`, `bad_music`, `empty` and so on. A clip with
nothing to hear in it is a failure even when the tool says it went well, and one that goes into a mix or a
join is refused before the tool starts (`unreadable`, or `bad_music` for the music): the tool would mix in no
music, or drop the clips after it, without a word. A FLAC or WebM written to a pipe has no length in its
header and is refused too: write it to a file. `timeout_s` is required and covers the whole call; the tool,
and whatever it started, is killed when it ends or when the call is cancelled. `max_bytes` and `max_seconds`
have defaults of 64 MiB and one hour. The clip goes back in the format it came in, one of `MIX_FORMATS`.

## Media for many companies

`cogno_vox.media` decides which engine may hear, speak or look for a company, and says what it cost. The plan, the
choices, the keys and the ledger are the host's, and so is every sentence: a refusal is a code.

```python
import asyncio

from cogno_vox.media import AudioGate, VoiceBook, speech_split


class Echo:                                 # stands in for a speech server
    async def transcribe(self, audio, filename):
        return type("Result", (), {"text": audio.decode(), "tier": "local:small"})()


async def cloud_allowed(company):
    return False


async def on_usage(usage):
    print(usage.kind, usage.company, usage.tier, usage.chars)


async def main():
    gate = AudioGate(
        cloud_allowed=cloud_allowed, on_usage=on_usage, max_bytes=1_000_000,
        local_url="http://localhost:8000/v1", local_model="small", tts_url="", tts_model="",
        voices=VoiceBook(by_language={}, default="alloy"), make_transcriber=lambda config: Echo())
    for note in (b"hello", b"x" * 2_000_000):
        heard = await gate.transcribe(company="acme", person="ana", audio=note, mime="audio/ogg")
        print(heard.refusal or heard.text)


asyncio.run(main())
print(speech_split("Custa R$ 16,90. Veja https://shop.example/a", language="pt",
                   closing="Mandei o link por escrito.", max_spoken_items=2))
```

It prints the line of the ledger, what was heard, the refusal of a note over `max_bytes`, and the two halves of a
reply:

```
stt acme local:small 5
hello
too_large
('Custa dezesseis reais e noventa centavos. Veja\n\nMandei o link por escrito.', 'https://shop.example/a')
```

| Piece | What it does |
| --- | --- |
| `AudioGate`, `VisionGate` | the plan, the size, the choice, the key, the engines and the ledger, behind one call |
| `is_refusal` | did the vision model decline instead of describing? |
| `model_is_served`, `arm` | is the self-hosted vision model there? Without it, no gate |
| `speech_split` | a written reply → what is spoken, and what goes in writing: links, addresses, codes, a long list |

A cloud engine is called only when the host offers its provider, the plan says `True` and the company has a key of
its own. Two options give up a safe default, and both are off: `keyless_cloud` (a picture may go out on the
operator's key) and `partial_amounts` (the first digits of an amount are said when the whole of it cannot be).

What a host decides is in [`docs/HOST_INTEGRATION.md`](docs/HOST_INTEGRATION.md).

## Two ways to shape a voice

Both are engine-agnostic in, engine-specific out, and both are **preferences** — an engine that cannot honour one speaks the same words and the call succeeds.

| | What it is | How it travels |
| --- | --- | --- |
| **emotion** | one discrete non-verbal cue — `chuckle`, `sigh` | an inline tag in the tier's dialect (`(chuckle)` for Dia, `<chuckle>` for Orpheus) |
| **delivery** | how the WHOLE utterance is said — three axes, plus a prose directive and a speed | engine config: `instructions` prose, or `voice_settings` numbers; `speed` on the `/v1/audio/speech` engines |

```python
from cogno_vox import DeliveryProfile

await synthesizer.synthesize(
    "Bom dia, tudo bem?",
    emotion="chuckle",                                   # a cue, if the tier has a dialect
    delivery=DeliveryProfile(                            # a shape, if the tier can be shaped
        style="warm", pace="slow",
        instructions="narrate like a calm bedtime story",  # free prose → the instructions field
        speed=0.9,                                         # → /v1/audio/speech engines; else ignored
    ),
)
```

`style` (`warm|reserved|empathetic`), `pace` (`fast|steady|slow`), `energy` (`high|normal|low`) — every axis optional, `""` meaning "engine default". Not every engine has a lever for every axis: on ElevenLabs `pace` maps to `stability` as the closest approximation (stated, not hidden), and `energy` maps to **nothing** — the obvious candidate, `similarity_boost`, is voice *adherence*, so `high` would hold the read closer to its reference, the opposite of what was asked. Between a wrong mapping and none, none. Three flat axes rather than one mood label because the host derives them from separate signals and collapsing them would force it to pick a winner where there is none.

Two further fields are **per-call overrides** a host may carry when it already has them: `instructions`, a free-form prose directive appended after the rendered axes (or standing alone), which reaches only an instruction engine's `instructions` field; and `speed`, a playback-rate multiplier clamped into `DELIVERY_SPEED_MIN`..`DELIVERY_SPEED_MAX` (`0.25`..`4.0`, `0.0` = "send no speed") and sent to the `/v1/audio/speech` engines that take one — OpenAI and Kokoro, which declare `accepts_speed`. A speed-only profile reaches such a tier even when it declares no tone dialect; an engine with no rate field (ElevenLabs, Grok, Gemini) ignores it. An out-of-range speed is **clamped, not dropped** — a speed is a continuous monotonic control, so its direction is unambiguous and clamping it keeps the voice note an out-of-range request would otherwise 400 away.

`sanitize_delivery(raw) -> (profile, dropped)` is pure and total: anything in, a valid profile out, never an exception. An unknown value is **dropped, never guessed** — correcting `friendly` to `warm` would put a tone on a voice nobody asked for, while dropping falls back to the engine default. Log `dropped` once per configuration, not per turn.

**Who can be shaped takes two answers, and both are required.** The *adapter* must be able to carry a profile — `DeliveryAwareBackend`, a second protocol like `ToolCallingBackend` beside `LLMBackend` in `cogno-anima` — **and** the *engine* must declare a dialect, `TierConfig(delivery_dialect="instructions"|"voice_settings")`.

The second is not inferable, and a review measured the hole: `OpenAICompatSynthesizer` drives OpenAI, Kokoro, Dia **and** Orpheus over the same HTTP shape, so asking the class alone answered "which transport is this" — a different question wearing the right question's clothes — and `instructions` was being sent to two tag engines whose own docs ignore it. Declared per tier, exactly like `emotion_dialect`.

Both are checked per tier, so a chain can mix a shaping engine with a plain one and a failover degrades the *delivery* instead of the call. A declared dialect is one lever; a `speed` on an `accepts_speed` tier is the other, and either is enough for `shapes_delivery` to route a profile to the shaped path. A profile that sets nothing takes the byte-identical path the code took before the feature existed.

`sanitize_delivery` is also the guard the **renderers** use, not just the entry point: a plain `dict` reaching `as_instructions` used to raise `AttributeError` from inside the backend's call and outside every `return b""` — which lost a voice note on a single-tier chain and recorded a circuit-breaker fault against a *healthy* engine on a mixed one.

## Which delivery a turn calls for

The tables above say what an engine *can* be told. `cogno_vox.emotion_policy` and
`cogno_vox.delivery_policy` decide what a given turn *should* sound like — deterministic tables over
signals the pipeline already produced, never a model's opinion:

| Function | Decides | Answers |
| --- | --- | --- |
| `will_speak(input_was_audio=, text_only=)` | whether the reply is spoken at all; ask it BEFORE the turn (to write for the ear) and AFTER it (to synthesize), so the two never disagree | `bool` |
| `emotion_hint(turn, wrote_for_the_contact=)` | whether a cue is allowed: only a joke in small talk, or something really done for a happy person; never with sensitive data, an upset or pressed person, a de-escalation, or a turn that did not complete | `"chuckle"` or `""` |
| `delivery_profile(turn, wrote_for_the_contact=)` | the shape: the persona's traits as the reply's writer *modulated* them; the same somber signals **steer** it (slower, lower, never bright) instead of switching it off; urgency speeds the pace up | a `dict` of axes, `{}` for the engine default |

```python
from cogno_anima import wrote_for_the_contact        # or any `(turn) -> bool` of your own
from cogno_vox import delivery_profile, emotion_hint, sanitize_delivery, will_speak

if will_speak(input_was_audio=msg_was_voice, text_only=prefers_text):
    cue = emotion_hint(turn, wrote_for_the_contact=wrote_for_the_contact)
    shape = delivery_profile(turn, wrote_for_the_contact=wrote_for_the_contact)
    await synthesizer.synthesize(reply, emotion=cue, delivery=sanitize_delivery(shape)[0])
```

The turn is read **by attribute** (`cogno-anima`'s `PipelineContext` has the shape, and so can any
object of yours), so this library still imports nothing from the pipeline; a missing attribute is
never an error. The predicate is required and has no default on purpose: "did this turn write
something for the person?" must be asked of the whole turn, and the convenient answer — the last
attempt's own flag — is wrong exactly when a draft was rejected and the turn was run again.

## Async by design

Everything is `async` (`httpx.AsyncClient`) to run under concurrent request load alongside `cogno-anima`/`cogno-engram`. Provider SDKs are lazy-imported behind extras (`pip install "cogno-vox[bedrock]"`); the OpenAI-compatible HTTP path needs no extra.

## Host-injected config (no YAML, no env contextvar)

The host owns tier selection (model ladder, per-tenant routing, BYOK). You hand the factory a `VoxConfig`:

```python
from cogno_vox import VoxConfig, TierConfig, create_transcriber, create_synthesizer

config = VoxConfig(
    transcribe_tiers=(
        TierConfig(provider="local", model="Systran/faster-whisper-small",
                   base_url="http://localhost:8000"),
        TierConfig(provider="groq", model="whisper-large-v3-turbo",
                   base_url="https://api.groq.com/openai/v1", api_key="gsk_..."),
    ),
    synthesize_tiers=(
        TierConfig(provider="local", model="kokoro",
                   base_url="http://localhost:8880/v1", voice="af_alloy"),
        TierConfig(provider="openai", model="tts-1", voice="alloy",
                   base_url="https://api.openai.com/v1", api_key="sk-..."),
    ),
    default_tts_format="opus",   # mandatory for Telegram native voice notes
)

stt = await create_transcriber(config).transcribe(audio_bytes, "voice.ogg")
print(stt.text, stt.tier, stt.elapsed_ms)

out = await create_synthesizer(config).synthesize("Olá, tudo bem?")
# out.audio (bytes), out.fmt, out.tier, out.elapsed_ms
```

An API key no request can carry (a line break or a typographic quote pasted with it) is refused before
there is a request, and the chain goes on to the next tier: `cogno_vox.credential`.

`split_text_for_tts()` slices long replies into ~30s segments (≈65 words) at sentence boundaries — one voice note each.

## What stays in the host

Provider/model selection, RBAC premium gating, BYOK & key rotation, the channel delivery (`sendVoice`/`sendMedia`) and the channel-mandated format choice. `cogno-vox` offers `opus`/`mp3`; the host decides.

The persona's traits and the facts of the turn are the host's too. What `cogno-vox` owns is the
translation into what an engine can be told and — see above — the policy that turns those facts into
a delivery. Both are usable alone: a host with its own policy hands over a `DeliveryProfile` and
never calls ours.

## The Cogno ecosystem

`cogno-vox` is one organ of **[Cogno](https://github.com/sudoers-ai)** — a family of
small, composable, Apache-2.0 libraries that together form a complete
conversational-agent platform. Each library owns a single concern and stays
infra-agnostic; a **host** assembles them into a running agent:

![The Cogno ecosystem](docs/assets/cogno-ecosystem.svg)

The open-source libraries are the organs; the **host is the body** that joins
them. Our reference host — `cogno-host`, with its `cogno-ui` dashboard — is the
private product layer, but it holds no special powers: everything it does rides
on the public seams documented in each library's `docs/HOST_INTEGRATION.md`, so
you can assemble a body of your own.

## Develop

```bash
pip install -e ".[dev]"
pytest tests/unit -q          # mocked HTTP, no network
ruff check cogno_vox && mypy cogno_vox
```

### Does shaping cost intelligibility?

A delivery profile changes HOW, never WHAT — and the one thing that can go wrong unnoticed is an engine honouring it by whispering or rushing. The round-trip bench measures exactly that:

```bash
python3 voxbench.py --delivery "style=warm,pace=slow"     # WER must not regress
```

The report says whether the engine **APPLIED** or **IGNORED** the profile, because "the WER did not move" means two different things and only one of them is a result.

### Live integration tests (gated, auto-skip)

`tests/integration` runs end-to-end against real local servers and **auto-skips**
unless pointed at them (same pattern as `cogno-engram`'s `ENGRAM_TEST_DSN`).
Validated against `fedirz/faster-whisper-server` (`Systran/faster-whisper-small`)
and `ghcr.io/remsky/kokoro-fastapi-cpu`. The bundled `docker-compose.yml` brings
both up:

```bash
docker compose up -d           # whisper :8000, kokoro :8880

VOX_TEST_WHISPER_URL=http://localhost:8000 \
VOX_TEST_KOKORO_URL=http://localhost:8880/v1 \
pytest tests/integration -q   # synth (Kokoro) -> transcribe (Whisper) round-trip
```

See [`docs/HOST_INTEGRATION.md`](docs/HOST_INTEGRATION.md) for wiring `cogno-vox`
onto the two edges of the pipeline.

## License

Apache-2.0.

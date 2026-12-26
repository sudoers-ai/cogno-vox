# Host integration

How a host (e.g. the Cogno SaaS gateway) wires `cogno-vox` onto the two edges of
the cognitive pipeline. `cogno-vox` converts audio ⇆ text and decides whether
and how a reply is spoken; everything else (persona, RBAC, model ladder, key
rotation, channel delivery) stays in the host.

```
inbound voice note ──▶ [vox STT] ──▶ cogno-anima ─…─▶ reply text ──▶ [vox TTS] ──▶ outbound voice note
                        transcribe                                    synthesize
```

## 1. Configure the chains (host owns tier selection)

The host builds a `VoxConfig` — the library never reads a YAML file or an env
contextvar. Tiers are tried in order; the first non-empty result wins, and the
chain raises only when **every** tier fails.

```python
from cogno_vox import VoxConfig, TierConfig, create_transcriber, create_synthesizer

config = VoxConfig(
    transcribe_tiers=(
        TierConfig(provider="local", model="Systran/faster-whisper-small",
                   base_url="http://localhost:8000"),
        TierConfig(provider="groq", model="whisper-large-v3-turbo",
                   base_url="https://api.groq.com/openai/v1", api_key=GROQ_KEY),
    ),
    synthesize_tiers=(
        TierConfig(provider="local", model="kokoro",
                   base_url="http://localhost:8880/v1", voice="af_alloy"),
        TierConfig(provider="openai", model="tts-1", voice="alloy",
                   base_url="https://api.openai.com/v1", api_key=OPENAI_KEY),
    ),
    default_tts_format="opus",   # mandatory for Telegram native voice notes
)

transcriber = create_transcriber(config)   # build once, reuse
synthesizer = create_synthesizer(config)
```

Per-tenant routing / model ladders / BYOK: the host composes a `VoxConfig` per
request (or caches per tenant). The library is stateless.

## 2. STT — inbound audio → text

```python
result = await transcriber.transcribe(audio_bytes, filename="voice.ogg")
ctx_text = result.text        # feed this into cogno-anima NOUMENO
#   result.tier      -> "local:Systran/faster-whisper-small" (which tier won)
#   result.elapsed_ms, result.chars  -> fold into your telemetry
```

`TranscriptionError` is raised for empty audio, an unsupported container, or all
tiers failing. Supported input containers: `ogg, mp3, wav, m4a, webm, flac, opus`.

> **Cold start:** the first call to a fresh `faster-whisper-server` downloads the
> model and can exceed the default 60s tier timeout. Bump `TierConfig.timeout`
> (the integration suite uses 180) or pre-warm the server.

## 3. TTS — reply text → audio

Slice long replies into ~30s voice notes, synthesize each, hand the bytes to the
channel:

```python
from cogno_vox import split_text_for_tts

for segment in split_text_for_tts(reply_text):
    out = await synthesizer.synthesize(segment)
    await channel.send_voice(out.audio, mime=out.fmt)   # host delivery
```

`out.fmt` is the container/codec (`opus` by default). `SynthesisError` is raised
only when every tier fails.

**What a failure says.** The three errors, and every log line about a tier, name the exception's class and
the HTTP status when there was an answer (`error=HTTPStatusError status=502`), never the exception's text:
it may quote the request, and the request carries the tier's API key. A tier you write yourself should
return the empty answer on failure; if it raises, the chain fails over and reports it the same way.

**A key no request can carry is refused before there is a request.** A header takes printable ASCII with no
space at either end; a line break or a typographic quote pasted with the key is the usual case, and so is
an empty key for a provider that has no call without one. The tier logs `error=CredentialError` and
answers empty, the chain goes on to the next, and the HTTP client is never given the key to quote.
`cogno_vox.credential.header_credential(key)` is the same reading, and raises `CredentialError`
(`credential_invalid`): ask it when a key is SAVED, which is when somebody is there to correct it, and in
a tier of your own, before you build its headers.

## What stays in the host

| Concern | Owner |
| --- | --- |
| Provider/model selection, per-tenant routing | host (builds `VoxConfig`) |
| RBAC premium gating (e.g. a `voice_response` skill) | host |
| BYOK & API-key rotation | host |
| Channel delivery (`sendVoice`/`sendMedia`) + ordering/delay | host |
| Channel-mandated format choice | host (lib offers `opus`/`mp3`) |
| Audio ⇆ text conversion + provider fallback | **cogno-vox** |
| Whether a reply is spoken (`will_speak`) | **cogno-vox**, from two flags the host passes: did the person send audio, does the persona answer in text only. It does not read the turn |
| With which cue and shape (`emotion_hint`, `delivery_profile`) | **cogno-vox**, from the turn the host hands over |
| Which writes count as done for the person (`wrote_for_the_contact`) | host |
| PDF → text layer in a sandboxed worker (`PdfTextExtractor`) | **cogno-vox** |
| Upload limits a plan allows (`max_bytes`, `max_pages`, `timeout_s`), the job runner | host |
| Voice over music, joined clips, a filter over a voice (`cogno_vox.mixing`) | **cogno-vox** |
| Which music, how loud, which filter, whether a clip that failed is kept, where a finished one is kept | host |
| Which engine may hear, speak or look for a company (`cogno_vox.media`) | **cogno-vox**, from the host's answers about plan, choice and key |
| The sentence for each refusal code, the voices, the labels, a persona's own prompt, the price of a call | host |

## Local servers

`docker-compose.yml` brings up the reference STT/TTS servers used by the live
integration suite:

```bash
docker compose up -d           # whisper :8000, kokoro :8880
```

See the README for the gated `pytest tests/integration` invocation.

## Delivery profile — what the host must decide

`cogno-vox` translates a `DeliveryProfile` into what each engine can be told. The **inputs** are all
host-side: the persona's configured traits (after any per-turn modulation), the contact's emotional
state, and the turn's own outcome.

`emotion_hint` and `delivery_profile` turn those inputs into a cue and a shape, applying the two
rules below. Hand them the finished turn and one predicate:

```python
from cogno_anima import wrote_for_the_contact
from cogno_vox import delivery_profile, emotion_hint, sanitize_delivery

cue = emotion_hint(turn, wrote_for_the_contact=wrote_for_the_contact)
shape = delivery_profile(turn, wrote_for_the_contact=wrote_for_the_contact)
result = await synthesizer.synthesize(reply, emotion=cue, delivery=sanitize_delivery(shape)[0])
```

They read `intent.sentiment` / `intent_class` / `pii_risk`, `id_result.goal_status` /
`emotional_override`, `superego_result.adjustments` / `blocked`, `ego_result.has_side_effects` and
`stop_reason`; what is absent is treated as "no signal". `wrote_for_the_contact(turn) -> bool` is
yours because only the host knows which writes are the person's and which are bookkeeping. If it
raises, the last attempt's `has_side_effects` is used instead — a voice note is never lost to a
preference.

A host with a policy of its own builds the profile itself:

```python
from cogno_vox import DeliveryProfile, sanitize_delivery

profile, dropped = sanitize_delivery({"style": style, "pace": pace, "energy": energy})
if dropped:
    log_once(f"delivery axes ignored: {dropped}")      # once per CONFIG, not per turn
result = await synthesizer.synthesize(reply, emotion=cue, delivery=profile or None)
```

Two rules worth carrying across the boundary:

* **the same source for text and voice.** If the host already suppressed a trait for this turn
  (humour on a somber message, detail on an escalation), the delivery profile must come from the
  *modulated* traits, not the declared ones — otherwise the reply reads sober and sounds cheerful.
* **the cue blocklist governs differently here, and the difference is the point.** For an
  `emotion` it is absolute: a laugh at an upset contact reads as mockery and has no gentler
  version, so PII / frustration / urgency / a handoff must produce no cue at all. A delivery
  DOES have a gentler version — and the upset contact is exactly who should be read to slowly
  and gently. Muting the profile there spends the feature everywhere except where it earns its
  keep.

  So let **the somber ones** — PII, frustration, a handoff — **steer** the shape instead of
  switching it off: down in energy, slower, never warm-and-bright. The rule survives — nothing
  should make a PII turn sound cheerful — but it belongs in the mapping, not in an early return.

  **Urgency is the member that goes the other way**, and carrying it in this list was an
  over-reach a review caught: a pressed contact is not calmed by a slow read, they are kept
  waiting. It steers `pace` to `fast` and leaves warmth alone. (Both halves correct an earlier
  version of this guide, which said "→ plain voice" for the whole list.)

And one question to ask in one place: `will_speak(input_was_audio=, text_only=)`. The host needs it
twice — before the turn, to have the reply written for the ear, and after it, to synthesize — and
two expressions are how a reply written to be read ends up spoken.

An engine that cannot shape delivery ignores the profile. That is by design and never an error —
do not treat an unshaped reply as a failure.

You **do** have to declare which engines can be shaped, on the tier itself:

```python
TierConfig(provider="openai", model="gpt-4o-mini-tts", delivery_dialect="instructions")
TierConfig(provider="elevenlabs", model="...",         delivery_dialect="voice_settings")
TierConfig(provider="local",  model="kokoro")          # "" — cannot be shaped, and is not asked
```

It is not inferable from the adapter: `OpenAICompatSynthesizer` drives OpenAI, Kokoro, Dia and
Orpheus over one HTTP shape and only the first honours `instructions`. Leaving it unset is the
safe default — the tier simply speaks unshaped.

### A free prose directive and a per-call speed

The profile carries two further fields a host may set directly when it already has them (a
scripted narrator's configured tone, say), both additive and both degrading to nothing where the
engine cannot honour them:

```python
DeliveryProfile(instructions="narrate like a calm bedtime story", speed=0.9)
```

* `instructions` is free-form prose, **appended after the rendered axes** (or used alone). It
  reaches an instruction engine's `instructions` field only — a parameter or plain engine never
  sees it. English, like the rendered axes.
* `speed` is a playback-rate multiplier for the `/v1/audio/speech` engines (OpenAI, Kokoro), which
  declare `accepts_speed`. It is clamped into `DELIVERY_SPEED_MIN`..`DELIVERY_SPEED_MAX`
  (`0.25`..`4.0`); `0.0` means "send no speed" and takes the engine default. Engines with no rate
  field (ElevenLabs, Grok, Gemini) ignore it — never an error.

A speed is enough on its own to reach a speed-capable tier: a profile that sets ONLY a speed shapes
an `/v1/audio/speech` tier even when that tier declares no tone dialect. `sanitize_delivery` still
absorbs anything — a non-string directive and a `bool`/non-numeric/non-finite/non-positive speed go
into `dropped` by kind (never guessed); an out-of-range speed is clamped, because a speed has an
unambiguous direction and clamping it keeps the voice note an out-of-range value would 400 away.


## PDF documents — the extractor a document index is handed

A host that indexes documents (`cogno_engram.ingest.ingest`) passes a `PdfTextExtractor` as the
`extractor`; the engram calls it with the ceilings as keywords and reads the answer by
attribute. Wire it once, at boot, and run `await extractor.selfcheck()` there too: every value
it returns must be a refusal (`PermissionError`, `OSError:24`, `OSError`, `MemoryError`), and
anything reading `allowed` is a door left open on that platform. The worker needs POSIX
`resource` limits; without them every extraction fails (`invalid`) rather than running outside
the sandbox.

## Voice over music — what the host must decide

`cogno_vox.mixing` runs `ffmpeg` and has no opinion about the sound. A host passes:

- **the levels** (`MixLevels`): the music alone, the music under the voice, the voice, and the four stretches:
  the fade in, the slide down before the voice, the way back up after it, the fade out. All seven are
  required, and none is worked out from another, so a sound is always somebody's choice;
- **the music**, as a path to a file the host trusts. The library only makes sure it is a regular file, an
  audio container and not empty; it does not know which folder is yours. A FLAC or WebM with no length in its
  header, which is what a pipe leaves, is refused (`bad_music`). Resolve a path a person typed
  (`os.path.realpath`) and refuse one that ends outside your own music folder, before the call;
- **the filter chain** of a voice, as configuration. Check it with `voice_filter_allowed` where it is saved, so
  a mistake is seen there and not on the first clip;
- **`timeout_s`**, for the whole call. Mixing takes a small fraction of the clip's length on a free machine;
  leave room for a busy one;
- **`work_dir`**, when the system's temporary folder is small or in memory. Each call makes its own private
  folder there and removes it.

**Look at the result before you store it.** `mix_music` and `apply_voice_filter` never raise for the clip, the
music or the tool: they give the voice back and say why. `no_music` and `no_filter` are answers: nothing was
asked. Any other `reason` is a failure, and the clip is the voice alone. A host that records a clip once and
serves it afterwards should refuse to store that one, and show the `reason`, or the failure stays there for
good. `join_clips` raises `JoinError` instead; with `unreadable`, its `index` says which clip (the first is
0). All of them raise `ValueError` for a setting that is not a sensible number, before anything runs. The log
lines are WARNING, listed in `LOGGING.md`, and carry a reason and an exit code or an exception's class.

The work runs in the event loop's default thread pool, one thread per call. A host that records many clips at
once should limit how many it starts: each is an `ffmpeg` process. Cancelling a call stops the wait at once
and kills its process within a fraction of a second. The tool is killed at the deadline, on cancellation and
when the program ends normally, but a program ended by a signal it does not handle cannot clean up and leaves
the tool running, so stop a host gracefully.

## Media for many companies — what the host must decide

`cogno_vox.media` holds the order of the decisions. A host passes:

- **`cloud_allowed(company)`**: may this plan spend at a cloud provider? Only `True` is a yes;
- **`routing(company)`**: the company's choices, `{"stt": "openai:whisper-1", "vision": "local:<model>"}`. A choice
  that cannot be read runs the self-hosted engine. A model with a tag is written `local:name:tag`: without the
  prefix, `name` reads as a provider;
- **the cloud providers it offers** (`cloud_stt`, `cloud_tts`, and `cloud` for pictures), by their names in
  `vision_providers()`. None is offered unless it is named, and a choice of another one is not used;
- **`key_for(company, provider)`**: the company's own key. Without one no cloud engine is called. Leave
  `keyless_cloud` off in a host with more than one company: with it a picture goes out on the operator's key, also
  for a company whose plan does not include a cloud provider;
- **`on_usage(usage)`**: the ledger. It is awaited after the call was made, and what it raises is a log line
  (`media_usage_lost`) and not an error: watch for that line, because the call is then on nobody's bill. A `usage`
  whose `tokens_reported` is `False` has unknown tokens, not free ones;
- **the limits, addresses, models, voices and labels.** None has a default. An address that is `""` means there is
  no such engine, and the gate can then answer `not_in_plan` or `not_configured` before any call;
- **the sentence for each refusal code**, in the language of whoever reads it.

At boot, ask for the self-hosted vision model and wire what comes back:
`gate = arm(gate, available=await model_is_served(url, model, timeout_s=2))`. No vision model says that it
cannot read, so a gate whose model is missing is worse than no gate.

What `VisionGate.analyze` returns is somebody else's text: a picture can hold any words, including words written
for a model. The label in front says where it came from; it does not make it safe to obey.

`transcribe` and `analyze` raise when every engine failed (`TranscriptionError`, `VisionError`); `synthesize`
returns `None`, and the reply goes as text.

`speech_split` turns the reply into its spoken half and its written half. A host passes the reply's language, the
sentence that says the rest went in writing, how many list items may be spoken, and what its own codes start with.
Synthesize the first half; when the second is not empty, send it as a message of its own after the audio. If the
audio fails, send the reply as it was written: the function does not change it. Only a Portuguese reply has its
figures said in words. Leave `partial_amounts` off: with it, `R$ 1500` is heard as a hundred and fifty.

# Changelog

## Unreleased

### Security

- **A failed provider call never reports the API key it was made with.** An exception of the HTTP client or
  of a provider SDK may quote its request, so its text no longer reaches a log line, a raised message or
  the metrics of a chain: what a failure says is the exception's class and, when the provider answered, the
  HTTP status. One definition, `cogno_vox.failure`, for every backend.
  - `event=tier_failed` and the vision lines read `error=<class> status=<code|none>`; `VisionError` for a
    chain whose tiers all failed names each one the same way (`local:m: ReadTimeout`).
  - A custom STT or TTS backend that raises, where the port asks for an empty answer, still fails over;
    when it was the last one the chain now raises `TranscriptionError` / `SynthesisError`, as it documents,
    with no other exception kept behind it (`__cause__` and `__context__` are empty).
  - The encoder, the keyframe extraction, the PDF renderer and the Dia server's 500 name the class too. New
    log events: `pdf_render_failed` and `pdf_render_unavailable`.
- **An API key no request can carry is refused before there is a request.** `cogno_vox.credential` reads it: a
  header takes printable ASCII with no space at either end. Anything else is `error=CredentialError` on the
  tier's line and the empty answer of a tier that failed, so the chain goes on to the next. An empty key is
  refused the same way by the providers that have no call without one (Grok, ElevenLabs, Gemini); a server
  that needs none is still asked without a header.

### Added

- **The voice policy** (`cogno_vox.emotion_policy`, `cogno_vox.delivery_policy`). `will_speak` answers
  whether a reply is spoken, from two flags the host passes (`input_was_audio`, `text_only`) — it does
  not read the turn, so it can be asked before it. `emotion_hint` and `delivery_profile` decide with
  which cue and in which shape, from a finished turn read by attribute; both take a required
  `wrote_for_the_contact` predicate.
- **`cogno_vox.mixing`** — a voice clip over music, clips joined in order, a filter over a voice, through
  `ffmpeg`. Imported by its path; an existing host changes nothing. Every number is the caller's.
  - `mix_music` lays one continuous track under a voice: it opens, ducks under the words and closes.
    `MixLevels` holds the three volumes and the four stretches (`fade_in_s`, `duck_s`, `rise_s`,
    `fade_out_s`), all required and none derived from another; `duck_filter` is the same mix as text, for a
    test that runs nothing. Anything that goes wrong gives the voice back with a `reason`, and that includes
    a voice (`unreadable`) or a music (`bad_music`) with no audio in it, or no length in its header.
    `Mixed.seconds` is the length measured in the clip, or `None`; never the one that was asked for.
  - `apply_voice_filter` runs an `ffmpeg` audio chain over a voice, with the same rule. A chain names only
    filters in `VOICE_FILTERS`; `voice_filter_allowed` checks one where it is configured.
  - `join_clips` joins clips with a pause between two, or raises `JoinError` with a `reason`. Each clip is
    measured before it is used: one that is only a header is refused as `unreadable`, with its `index`, and
    so is a FLAC or WebM with no length in its header. A join shorter than `MIN_JOIN_SHARE` of its clips and
    pauses is refused as `empty`.
  - `probe_seconds` and `mime_for_format`: a file's length, a container's `Content-Type`.
  - What the tool wrote is measured before it is believed, by the audio in the file and not by what its
    header says: a header with nothing to hear in it, which is what silence removal leaves of a quiet voice,
    is a failure (`empty`) and never a success.
  - Each call has a required `timeout_s` for all its work, runs in a thread, writes only in a temporary
    folder and refuses a playlist under an audio name. At the deadline, or when the call is cancelled, the
    tool is killed with everything it started. Its log lines are in `LOGGING.md`.
- **`cogno_vox.media`** — what decides, for one company at a time, which engine may hear a voice note, speak a
  reply or read a picture, and says what it cost. Imported by its path; an existing host changes nothing.
  - `AudioGate.transcribe` / `.synthesize` and `VisionGate.analyze`: the plan (`cloud_allowed`), the size, the
    company's choice and key, the self-hosted engine behind them, and the ledger (`on_usage`, required;
    `unmetered` keeps none). A gate that will not do the work answers with a code (`AUDIO_REFUSALS`,
    `VISION_REFUSALS`), never with a sentence.
  - A cloud engine is called only for a company whose plan says `True` and with that company's key. For pictures,
    `keyless_cloud=True` lets the chain take the key of the process's environment instead, whatever the plan
    says; it is off by default, and unsafe for a host with more than one company.
  - `is_refusal`: a vision model that declines to describe a picture, in Portuguese, English and Spanish.
    `model_is_served` and `arm` switch pictures off when the self-hosted model is not there.
  - `speech_split`: a written reply as what is spoken and what goes in writing. Links, street addresses and the
    host's codes are written, and so is a list with more than `max_spoken_items` items, whole. In Portuguese
    amounts, hours and dates are said in words; an amount that is not a whole one, such as `R$ 2,5` or
    `R$ 2 mil`, stays as it was written, unless `partial_amounts=True` asks for its first digits.
  - `VoiceBook`, `ExpressiveTier`, `OriginLabels`: every voice, address, limit and label is the host's; none has a
    default. The log lines are in `LOGGING.md`.

### Changed

- **A release is published only after the unit suite passes on it**, and only from a tag that is the version
  in `pyproject.toml`.
- **`py.typed` is declared as package data**, and a test looks for it inside a built wheel.

## 0.1.3

### Added

- **A delivery profile can now carry a free-form tone directive and a per-call speed**, both
  additive and both degrading to nothing where the engine has no lever for them:
  - `DeliveryProfile.instructions` — prose the caller already has in hand, appended after the
    rendered axes (or standing alone). It reaches an instruction engine's `instructions` field
    only; a parameter or plain engine never sees it.
  - `DeliveryProfile.speed` — a playback-rate multiplier sent to the `/v1/audio/speech` engines
    that accept one (OpenAI, Kokoro), clamped into `DELIVERY_SPEED_MIN`..`DELIVERY_SPEED_MAX`
    (`0.25`..`4.0`); `0.0` means "send no speed". `OpenAICompatSynthesizer` declares
    `accepts_speed = True`, so a speed-only profile reaches it even when the tier declares no
    tone dialect; `shapes_delivery` gained a second lever accordingly. Engines without a rate
    field (ElevenLabs, Grok, Gemini) ignore it — never an error, never a failover.
  - `sanitize_delivery` stays total: a non-string directive and a `bool`/non-numeric/non-finite/
    non-positive speed are reported in `dropped` by kind (never guessed); an out-of-range number
    is clamped (a speed is a continuous, monotonic control, so its direction is unambiguous and
    clamping it keeps the voice note that an out-of-range request would otherwise 400 away).
  - A profile that sets neither field renders the byte-identical payload as before.

## 0.1.2

### Added

- **The vision provider table is public** — `vision_providers()` (a read-only `name →
  (base_url, key_env)` view in offer order), `vision_base_url(name)` and `vision_key_env(name)`,
  mirroring `cogno_synapse`'s provider accessors. A host that offers image reading, or
  OpenAI-compatible STT/TTS over the same endpoints, keeps ONE copy of these base URLs by
  reading them here instead of a second table that drifts. The underlying dict stays private.

- **Plain-callable voice adapters** (`cogno_vox.adapters`) — `build_transcriber` and
  `build_synthesizer` wrap a `TranscriberBackend` / `SynthesizerBackend` as the plain callables
  `Callable[[bytes, str], Awaitable[str]]` and `Callable[[str], Awaitable[tuple[bytes, str]]]`,
  so a channel layer injects STT/TTS without importing this library. Exported alongside the
  `Transcriber` / `Synthesizer` type aliases and `filename_for_mime(mime) -> str`, the MIME→
  filename-hint mapping (conservative `audio.ogg` default).

### Fixed

- **`OpenAICompatVisionAnalyzer` disables reasoning at the LOCAL tier only.** A local vision
  reader (e.g. `qwen3.5:8b`) reasons by default and blows past the 60s image budget on
  WhatsApp. The request now carries `reasoning_effort="none"` when `tier.provider == "local"`;
  cloud providers (`openai`, `groq`, …) never receive the field, and the Anthropic backend is
  untouched. The 60s timeout is unchanged.
  - Measured on a synthetic image: `qwen3.5:8b` with `reasoning_effort="none"` → HTTP 200 in
    24.4s (<60s); `llava:latest` with `none` → HTTP 200 in 11.0s, no 4xx (the fallback does
    not trip).

## 0.1.1 — 2026-11-06 — release to PyPI of the changes below

Publishes every «Unreleased» entry below, merged since 0.1.0. No change of its own.

## Unreleased

### Added

- **`PdfTextExtractor`** (`cogno_vox.pdf_text`) — the TEXT LAYER of an untrusted PDF, read in a
  sandboxed worker (F2.4). Satisfies `cogno_engram.documents.TextExtractor` structurally (no
  import either way): bytes + `max_bytes`/`max_pages`/`timeout_s` in, `pages[].number/.text` and
  `outline[].level/.title/.page` out, or `PdfExtractionError.reason` in
  `no_text`/`over_limit`/`encrypted`/`invalid`/`timeout`.
  - byte ceiling and header checked BEFORE a worker exists; page count refused over
    `max_pages` BEFORE any page is read;
  - worker = separate process (`python -E -c`, empty cwd, minimal env) killed at `timeout_s`,
    with its own `RLIMIT_CPU`; inside, every descriptor above stdio is closed and
    `RLIMIT_NOFILE` = 3 (no socket, no file — at the kernel level, measured by `selfcheck()`),
    `RLIMIT_AS`, `RLIMIT_FSIZE` 0, `RLIMIT_NPROC` 0; lazily-loaded paths warmed up on a
    document of our own first (measured: the first `get_text_range` imports a codec, which
    opens a file);
  - text layer only: forms never initialised (no JavaScript), no attachments, no links, no
    rendering.
- **Extra `pdf`** = `pypdfium2` alone (no opencv/numpy). CI installs `.[vision,pdf]`.

- **Delivery profile** — `DeliveryProfile(style, pace, energy)`, an engine-agnostic description
  of HOW an utterance is said, distinct from the existing `emotion` cue (one discrete tag).
  `synthesize(..., delivery=)` carries it; `cogno_vox.delivery` renders it per engine family
  (`instructions` prose for OpenAI-compatible, `voice_settings` numbers for ElevenLabs).
- `DeliveryAwareBackend` — an **optional** second protocol — plus `TierConfig.delivery_dialect`,
  the engine's own declaration. Both are required and both are checked per tier: one adapter
  class drives OpenAI, Kokoro, Dia and Orpheus, so the class alone cannot say who honours a
  profile. An engine that cannot shape delivery speaks the same words and the call succeeds; a
  failover from a shaping tier to a plain one degrades the delivery, never the call.
- `sanitize_delivery(raw) -> (profile, dropped)` — pure and total (a dict with mixed key types,
  a value whose `__str__` raises, a bare string: all absorbed); an unknown axis value is dropped
  rather than guessed, and `dropped` names what to log once per configuration. The renderers
  coerce through it too, so a plain `dict` can never escape as an exception from inside a
  backend call.
- `voxbench.py --delivery "style=warm,pace=slow"` — measures whether shaping costs
  intelligibility, and reports **APPLIED** vs **IGNORED** so an unmoved WER cannot be read as
  a result when nothing was applied.

A caller that passes no profile takes the byte-identical path as before.


## 0.1.0 — 2026-07-25

First public release on PyPI.

Voice/audio I/O edge for the Cogno cognitive pipeline — speech-to-text (STT) in, text-to-speech (TTS) out, with provider-agnostic fallback chains

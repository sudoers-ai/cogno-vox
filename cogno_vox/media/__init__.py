"""
cogno_vox.media — what a message that is not text goes through, on its way in and on its way out.

The rest of the package turns bytes into text and text into bytes. This sub-package decides, for one company
at a time, WHICH engine may do it, and says what it cost:

* :mod:`cogno_vox.media.audio` — :class:`AudioGate`: a voice note in, a spoken reply out;
* :mod:`cogno_vox.media.vision` — :class:`VisionGate`: a picture or a document in; and whether what the model
  wrote describes the picture at all (:func:`is_refusal`);
* :mod:`cogno_vox.media.speech_text` — :func:`speech_split`: a written reply made ready for the ear, and the
  part of it that has to go in writing.

Three things are the host's, and come in as arguments: the rules of a plan (``cloud_allowed``), the ledger
(``on_usage``), and every word a person or a model reads. A gate that will not do the work answers with a CODE
(:data:`AUDIO_REFUSALS`, :data:`VISION_REFUSALS`); the sentence for it is the host's. There is no default for a
limit, an address, a model or a voice.

Imported by its path; the root package does not import it.
"""

from cogno_vox.media.audio import (
    AudioGate,
    ExpressiveTier,
    Heard,
    VoiceBook,
    build_stt_config,
    build_tts_config,
)
from cogno_vox.media.choice import split_choice
from cogno_vox.media.speech_text import speech_split
from cogno_vox.media.types import (
    AUDIO_REFUSALS,
    DISABLED,
    KIND_STT,
    KIND_TTS,
    KIND_VISION,
    MEDIA_KINDS,
    NOT_CONFIGURED,
    NOT_IN_PLAN,
    TOO_LARGE,
    UNREADABLE,
    VISION_REFUSALS,
    CloudAllowed,
    KeyFor,
    MediaUsage,
    OnUsage,
    Routing,
    unmetered,
)
from cogno_vox.media.vision import (
    OriginLabels,
    Seen,
    VisionGate,
    arm,
    build_vision_config,
    is_refusal,
    model_is_served,
    prompt_with_clause,
    read_vision_choice,
    vision_personas,
    with_origin,
)

__all__ = [
    # audio
    "AudioGate", "Heard", "VoiceBook", "ExpressiveTier", "build_stt_config", "build_tts_config",
    # vision
    "VisionGate", "Seen", "OriginLabels", "arm", "build_vision_config", "is_refusal", "model_is_served",
    "prompt_with_clause", "read_vision_choice", "vision_personas", "with_origin",
    # speech
    "speech_split",
    # shared
    "split_choice", "MediaUsage", "OnUsage", "CloudAllowed", "KeyFor", "Routing", "unmetered",
    "KIND_STT", "KIND_TTS", "KIND_VISION", "MEDIA_KINDS",
    "TOO_LARGE", "NOT_IN_PLAN", "NOT_CONFIGURED", "DISABLED", "UNREADABLE",
    "AUDIO_REFUSALS", "VISION_REFUSALS",
]

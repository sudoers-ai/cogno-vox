"""cogno-vox — voice/audio I/O edge for the Cogno cognitive pipeline.

STT before the mind, TTS after it:
    gateway -> [vox STT] -> cogno-anima -> [vox TTS] -> gateway

The core imports neither cogno-anima nor cogno-engram: it converts audio <-> text
behind capability-scoped protocols with provider-agnostic fallback chains, and
holds the policy of the spoken reply — whether to speak, from two flags the host
passes; with which cue and in which shape, from a finished turn read by attribute.
"""

from cogno_vox.adapters import (
    Synthesizer,
    Transcriber,
    build_synthesizer,
    build_transcriber,
    filename_for_mime,
)
from cogno_vox.chunker import split_text_for_tts
from cogno_vox.delivery import (
    as_instructions,
    as_voice_settings,
    sanitize_delivery,
    shapes_delivery,
)
from cogno_vox.delivery_policy import delivery_profile, will_speak
from cogno_vox.emotion_policy import emotion_hint
from cogno_vox.factory import (
    create_synthesizer,
    create_transcriber,
    create_vision_analyzer,
    vision_base_url,
    vision_key_env,
    vision_providers,
)
from cogno_vox.text_prep import apply_emotion, clean_text_for_tts, strip_emotion_tags
from cogno_vox.ports import (
    DeliveryAwareBackend,
    SynthesisError,
    SynthesizerBackend,
    TranscriberBackend,
    TranscriptionError,
    VisionAnalyzerBackend,
    VisionError,
    VoxError,
)
from cogno_vox.synthesizer import (
    ElevenLabsSynthesizer,
    FallbackSynthesizer,
    GeminiSynthesizer,
    GrokSynthesizer,
    OpenAICompatSynthesizer,
)
from cogno_vox.transcriber import (
    BedrockTranscriber,
    FallbackTranscriber,
    GeminiTranscriber,
    OpenAICompatTranscriber,
)
from cogno_vox.types import (
    SUPPORTED_INPUT_FORMATS,
    SUPPORTED_VISION_FORMATS,
    VALID_DELIVERY_ENERGY,
    VALID_DELIVERY_PACE,
    VALID_DELIVERY_STYLE,
    VALID_DELIVERY_DIALECTS,
    DELIVERY_INSTRUCTIONS,
    DELIVERY_VOICE_SETTINGS,
    DELIVERY_SPEED_MIN,
    DELIVERY_SPEED_MAX,
    DeliveryProfile,
    SynthesisResult,
    TierConfig,
    TranscriptionResult,
    VisionAnalysisResult,
    VoxConfig,
)
from cogno_vox.vision import FallbackVisionAnalyzer, OpenAICompatVisionAnalyzer
from cogno_vox.pdf_text import (
    PDF_REASONS,
    PdfExtractionError,
    PdfTextExtractor,
    pdf_support_available,
)

__version__ = "0.1.3"

__all__ = [
    "__version__",
    # ports + errors
    "TranscriberBackend", "SynthesizerBackend", "DeliveryAwareBackend", "VisionAnalyzerBackend",
    "VoxError", "TranscriptionError", "SynthesisError", "VisionError",
    # types
    "VoxConfig", "TierConfig", "TranscriptionResult", "SynthesisResult", "VisionAnalysisResult",
    "SUPPORTED_INPUT_FORMATS", "SUPPORTED_VISION_FORMATS",
    # delivery profile (HOW the words are said)
    "DeliveryProfile", "VALID_DELIVERY_STYLE", "VALID_DELIVERY_PACE",
    "VALID_DELIVERY_ENERGY", "VALID_DELIVERY_DIALECTS", "DELIVERY_INSTRUCTIONS",
    "DELIVERY_VOICE_SETTINGS", "DELIVERY_SPEED_MIN", "DELIVERY_SPEED_MAX",
    "sanitize_delivery", "shapes_delivery",
    "as_instructions", "as_voice_settings",
    # the policy: WHETHER to speak, WHEN a cue is allowed, WHICH shape a turn calls for
    "will_speak", "emotion_hint", "delivery_profile",
    # chains
    "FallbackTranscriber", "FallbackSynthesizer", "FallbackVisionAnalyzer",
    # transcriber backends
    "OpenAICompatTranscriber", "GeminiTranscriber", "BedrockTranscriber",
    # synthesizer backends
    "OpenAICompatSynthesizer", "GrokSynthesizer",
    "ElevenLabsSynthesizer", "GeminiSynthesizer",
    # vision backends
    "OpenAICompatVisionAnalyzer",
    # PDF text layer, sandboxed (cogno_engram.documents.TextExtractor, structurally)
    "PdfTextExtractor", "PdfExtractionError", "PDF_REASONS", "pdf_support_available",
    # plain-callable adapters (wire a backend into a host's channel seam)
    "build_transcriber", "build_synthesizer", "filename_for_mime", "Synthesizer", "Transcriber",
    # factory + utils
    "create_transcriber", "create_synthesizer", "create_vision_analyzer",
    # vision/audio provider table (name → base_url / key_env), so a host keeps one copy
    "vision_providers", "vision_base_url", "vision_key_env",
    "split_text_for_tts",
    "apply_emotion",
    "clean_text_for_tts",
    "strip_emotion_tags",
]



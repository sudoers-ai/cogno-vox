"""
cogno_vox.delivery_policy — HOW this turn's spoken reply should be delivered, and WHETHER it is
spoken at all.

Sibling of :mod:`cogno_vox.emotion_policy`, and the difference between them is the whole design.
``emotion_hint`` decides whether to place a **discrete cue** (a chuckle) — a thing that is either
there or not, with no middle. ``delivery_profile`` decides a **shape**: the three graded axes
:mod:`cogno_vox.delivery` renders per engine (prose ``instructions``, numeric ``voice_settings``,
or nothing at all).

**The source is the MODULATED adjustments, not the persona's declared traits.** The stage that
writes the reply reports what it applied in ``superego_result.adjustments``, AFTER its own
modulation, so if this turn already dropped humour (a somber message) or swapped detail for
brevity (an escalation), the voice inherits that decision instead of re-deriving it. Text and
audio out of one list — the alternative is a reply that reads sober and sounds cheerful.

**The cue blocklist does not govern here the same way.** A laugh at an upset person reads as
mockery and has no gentler version, so it is blocked outright. A *delivery* does have one — the
upset person is exactly who should be read to slowly and gently — and muting the feature there
would spend it everywhere except where it earns its keep. So the somber signals do not switch the
profile off, they **steer** it: down in energy, slower, never warm-and-bright. Nothing here can
make a sensitive turn sound cheerful, but the mapping does that, not an early return.

The turn is read by attribute (see :mod:`cogno_vox.emotion_policy`); nothing is imported from the
pipeline.
"""

from __future__ import annotations

from typing import Any, Iterable

from cogno_vox.emotion_policy import WrotePredicate, _turn_wrote


def will_speak(*, input_was_audio: bool, text_only: bool) -> bool:
    """Will THIS turn's reply be delivered as speech? — the ONE definition.

    Two places need the answer: BEFORE the turn, so the reply is written to be heard rather than
    read; and AFTER it, where the channel decides whether to synthesize. Both asking one predicate
    is what keeps the written-to-be-spoken reply and the speech from ever disagreeing — the reason
    this is a function and not two expressions.

    A reply is spoken when the person sent audio (``input_was_audio``) AND the persona is not
    configured to answer in text only (``text_only``). Keyword-only, so the two flags are never
    swapped at a call site.
    """
    return bool(input_was_audio) and not bool(text_only)


# Signals that must never be read brightly: sensitive data and a de-escalation. The same family
# the cue blocklist guards, acting on energy instead of on presence.
_SOMBER_PREFIXES = ("pii:", "override:")

# ...and the UPSET PERSON. The adjustments list cannot carry this one: FRUSTRATED arrives there as
# `tone:empathetic` (not a somber token) and NEGATIVE as nothing at all, so the sentiment is read
# off the turn, the way `emotion_hint` reads it. Without it a warm persona is read brightly at
# exactly the person this policy exists for.
_SOMBER_SENTIMENTS = frozenset({"FRUSTRATED", "NEGATIVE"})
# URGENT is upsetting too but wants the OPPOSITE pace: someone pressed is not calmed by a slow
# read, they are kept waiting. It steers pace on its own, below.
_URGENT = "URGENT"
# The tone hints the reply's writer emits, mapped to the shape they imply. `style:warm` (small
# talk) is here because it is the token that literally says warm. `style:creative` is deliberately
# absent — a creative TASK says nothing about how to SPEAK it.
_TONE_STYLE = {"tone:empathetic": "empathetic", "tone:playful": "warm",
               "tone:engaging": "warm", "style:warm": "warm"}
# The persona's own traits, AFTER this turn's modulation.
_TRAIT_STYLE = {"trait:empathetic": "empathetic", "trait:warm": "warm",
                "trait:reserved": "reserved"}


def _has(adjustments: "set[str]", *prefixes: str) -> bool:
    return any(a.startswith(prefixes) for a in adjustments)


def delivery_profile(ctx: Any, *, wrote_for_the_contact: WrotePredicate) -> "dict[str, str]":
    """The delivery axes for this turn, or ``{}`` (every engine default).

    A plain ``dict`` with any of ``style``, ``pace`` and ``energy``, ready for
    :func:`cogno_vox.delivery.sanitize_delivery` or for a process boundary. Every read is
    defensive: a partial turn (blocked, answered from a cache, a stub) yields ``{}``, which is
    exactly what a caller who says nothing gets. A voice reply must never be lost to a preference.

    ``wrote_for_the_contact`` is required for the reason given in
    :func:`cogno_vox.emotion_policy.emotion_hint`.
    """
    result = getattr(ctx, "superego_result", None)
    raw = getattr(result, "adjustments", None) or []
    if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
        return {}
    adjustments = {str(a) for a in raw}

    sentiment = str(getattr(getattr(ctx, "intent", None), "sentiment", "") or "")
    somber = _has(adjustments, *_SOMBER_PREFIXES) or sentiment in _SOMBER_SENTIMENTS
    urgent = "tone:direct" in adjustments or sentiment == _URGENT
    stop = str(getattr(ctx, "stop_reason", "") or "")
    blocked = bool(getattr(result, "blocked", False)) or (stop not in ("", "completed"))

    profile: dict[str, str] = {}

    # ── style: the persona's modulated trait wins over the turn's tone hint ──
    # The trait is what was configured for this persona (already adjusted for this message); the
    # tone hint is a per-turn read. When they disagree the persona is the identity and the hint is
    # the weather.
    for key, style in _TRAIT_STYLE.items():
        if key in adjustments:
            profile["style"] = style
            break
    else:
        for key, style in _TONE_STYLE.items():
            if key in adjustments:
                profile["style"] = style
                break
    # ...except that a sensitive or de-escalating turn is never read warmly, whatever the persona
    # declared. This is the cue blocklist's rule, applied to a shape.
    if (somber or blocked) and profile.get("style") == "warm":
        profile["style"] = "empathetic"

    # ── pace ──────────────────────────────────────────────────────────────
    # SOMBERNESS FIRST, and the order is the decision: a person with a frustration streak who
    # demands something "right now" is both pressed and being de-escalated, and reading a
    # de-escalation fast is how a de-escalation stops working.
    if somber or blocked:
        profile["pace"] = "slow"
    elif urgent:
        profile["pace"] = "fast"

    # ── energy ────────────────────────────────────────────────────────────
    if somber or blocked:
        profile["energy"] = "low"
    elif _completed_something_real(ctx, wrote_for_the_contact) and not urgent:
        profile["energy"] = "high"            # something real got DONE, and nobody is rushing

    return profile


def _completed_something_real(ctx: Any, wrote_for_the_contact: WrotePredicate) -> bool:
    """A finished goal that actually wrote something — the one case worth lifting the voice for.

    A completed goal with no side effect is a conversation ending politely, not an achievement,
    and a voice that celebrates every goodbye stops meaning anything.
    """
    if str(getattr(getattr(ctx, "id_result", None), "goal_status", "")) != "COMPLETED":
        return False
    return _turn_wrote(ctx, wrote_for_the_contact)

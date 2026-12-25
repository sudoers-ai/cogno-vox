"""
cogno_vox.emotion_policy — WHEN a spoken reply may carry a non-verbal cue.

:func:`cogno_vox.text_prep.apply_emotion` knows HOW to voice a cue in each engine's dialect.
This module is the policy in front of it: a deterministic table over the closed vocabularies a
finished turn already carries (sentiment, intent class, PII risk, goal status, stop reason) —
auditable and unit-testable, never a model's judgement ("the model found it funny" is not a
policy).

A cue is the EXCEPTION, not the rule: a narrow allowlist behind a hard blocklist. A misplaced
laugh (sensitive data, a frustrated listener, bad news) costs more trust than a hundred missed
chuckles earn — when in doubt the answer is ``""``, plain speech.

The turn is read by attribute, so any object with the shape works and this library still imports
nothing from the pipeline: ``intent.sentiment`` / ``intent.intent_class`` / ``intent.pii_risk``,
``id_result.goal_status`` / ``id_result.emotional_override``, ``superego_result.blocked``,
``ego_result.has_side_effects`` and ``stop_reason``. A missing one is never an error.
"""

from __future__ import annotations

from typing import Any, Callable

#: "Did THIS TURN write something for the person it is talking to?" — asked of the whole turn, in
#: every attempt. The caller supplies it (``cogno_anima.wrote_for_the_contact`` is one), because
#: only the caller knows which of its writes are the person's and which are bookkeeping.
WrotePredicate = Callable[[Any], bool]

# Sentiments that must NEVER get a cue — an irritated or pressed person hears a laugh as mockery;
# empathy there is calm wording and calm delivery, never a tag.
_SOMBER_SENTIMENTS = frozenset({"FRUSTRATED", "NEGATIVE", "URGENT"})

# Sentiments warm enough to celebrate a completed goal with.
_WARM_SENTIMENTS = frozenset({"POSITIVE", "PLAYFUL"})


def emotion_hint(ctx: Any, *, wrote_for_the_contact: WrotePredicate) -> str:
    """The engine-agnostic cue for this turn's spoken reply, or ``""`` (none).

    Reads only closed-vocabulary signals off the finished turn, and every read is defensive: a
    partial turn (blocked, answered from a cache) simply yields ``""``.

    ``wrote_for_the_contact`` is required, with no default: the convenient one — the final
    attempt's own ``has_side_effects`` — is wrong exactly when an attempt was retried, and a
    caller should not get that answer by saying nothing.
    """
    intent = getattr(ctx, "intent", None)
    if intent is None:
        return ""
    sentiment = getattr(intent, "sentiment", "") or ""
    pii_risk = getattr(intent, "pii_risk", "") or ""

    # ── hard blocklist ────────────────────────────────────────────────────
    if pii_risk not in ("", "NONE", "LOW"):
        return ""                              # sensitive subject → sober voice
    if sentiment in _SOMBER_SENTIMENTS:
        return ""                              # never a cue at an upset/pressed person
    if getattr(getattr(ctx, "id_result", None), "emotional_override", None):
        return ""                              # a frustration streak is being de-escalated
    if getattr(ctx, "stop_reason", "") not in ("", "completed"):
        return ""                              # blocked/handoff/clarification → plain
    if getattr(getattr(ctx, "superego_result", None), "blocked", False):
        return ""

    # ── narrow allowlist ──────────────────────────────────────────────────
    intent_class = getattr(intent, "intent_class", "") or ""
    if sentiment == "PLAYFUL" and intent_class == "SOCIAL":
        return "chuckle"                       # they joked in small talk → smile back
    if (sentiment in _WARM_SENTIMENTS
            and getattr(getattr(ctx, "id_result", None), "goal_status", "") == "COMPLETED"
            and _turn_wrote(ctx, wrote_for_the_contact)):
        return "chuckle"                       # something real got DONE for a happy person
    return ""


def _turn_wrote(ctx: Any, wrote_for_the_contact: WrotePredicate) -> bool:
    """Did THIS TURN write, in any attempt? Shared with :mod:`cogno_vox.delivery_policy`.

    ``ctx.ego_result`` is the SURVIVING attempt: it is replaced when a draft is rejected and the
    turn is run again. A turn that made the booking, had its draft rejected and was re-voiced
    without tools therefore reports "no side effect" about a turn that wrote. The predicate reads
    the whole turn; the surviving attempt is only what is left when the predicate itself fails —
    a cue is worth nothing next to a reply, so nothing here may raise.
    """
    try:
        return bool(wrote_for_the_contact(ctx))
    except Exception:                   # noqa: BLE001 — a partial turn must never cost the reply
        return bool(getattr(getattr(ctx, "ego_result", None), "has_side_effects", False))

"""WHEN a spoken reply may carry a cue — a deterministic allowlist behind a blocklist."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cogno_vox import emotion_hint
from cogno_vox.text_prep import apply_emotion


def _call(ok=True, side_effect=True):
    return SimpleNamespace(tool="book", ok=ok, side_effect=side_effect)


def wrote(ctx):
    """The caller's predicate: reads the TURN's calls, never the surviving attempt's summary."""
    return any(c.ok and c.side_effect for c in ctx.turn_executions)


def _ctx(*, sentiment="NEUTRAL", intent_class="INFORMATION_REQUEST", pii_risk="NONE",
         goal_status="", emotional_override="", stop_reason="completed", calls=(), blocked=False):
    # The double carries the FACTS (the calls), not the conclusion: a bare `has_side_effects=True`
    # would satisfy a policy that never asked the predicate.
    return SimpleNamespace(
        intent=SimpleNamespace(sentiment=sentiment, intent_class=intent_class, pii_risk=pii_risk),
        id_result=SimpleNamespace(goal_status=goal_status, emotional_override=emotional_override),
        ego_result=SimpleNamespace(has_side_effects=False),
        turn_executions=list(calls),
        superego_result=SimpleNamespace(blocked=blocked),
        stop_reason=stop_reason)


def hint(ctx, predicate=wrote):
    return emotion_hint(ctx, wrote_for_the_contact=predicate)


# ── allowlist ─────────────────────────────────────────────────────────────

def test_playful_small_talk_gets_a_chuckle():
    assert hint(_ctx(sentiment="PLAYFUL", intent_class="SOCIAL")) == "chuckle"


@pytest.mark.parametrize("sentiment", ["POSITIVE", "PLAYFUL"])
def test_something_done_for_a_happy_person_gets_a_chuckle(sentiment):
    assert hint(_ctx(sentiment=sentiment, intent_class="ACTION_REQUEST",
                     goal_status="COMPLETED", calls=[_call()])) == "chuckle"


def test_the_cue_is_one_the_library_can_voice():
    cue = hint(_ctx(sentiment="PLAYFUL", intent_class="SOCIAL"))
    assert apply_emotion("Done.", cue, "dia") == "Done. (chuckle)"


# ── the default is SILENCE ────────────────────────────────────────────────

def test_a_neutral_turn_is_plain():
    assert hint(_ctx()) == ""


def test_a_neutral_person_gets_no_cue_even_when_something_was_done():
    assert hint(_ctx(goal_status="COMPLETED", calls=[_call()])) == ""


@pytest.mark.parametrize("sentiment", ["NEUTRAL", "POSITIVE"])
def test_small_talk_that_is_not_a_joke_is_plain(sentiment):
    assert hint(_ctx(sentiment=sentiment, intent_class="SOCIAL")) == ""


def test_playful_outside_small_talk_is_plain():
    assert hint(_ctx(sentiment="PLAYFUL", intent_class="ACTION_REQUEST")) == ""


@pytest.mark.parametrize("calls", [[], [_call(ok=False)], [_call(side_effect=False)]])
def test_a_completed_goal_that_wrote_nothing_is_plain(calls):
    assert hint(_ctx(sentiment="POSITIVE", goal_status="COMPLETED", calls=calls)) == ""


def test_a_write_without_a_completed_goal_is_plain():
    assert hint(_ctx(sentiment="POSITIVE", goal_status="ACTIVE", calls=[_call()])) == ""


# ── hard blocklist ────────────────────────────────────────────────────────

@pytest.mark.parametrize("sentiment", ["FRUSTRATED", "NEGATIVE", "URGENT"])
def test_an_upset_or_pressed_person_never_gets_a_cue(sentiment):
    assert hint(_ctx(sentiment=sentiment, intent_class="SOCIAL",
                     goal_status="COMPLETED", calls=[_call()])) == ""


@pytest.mark.parametrize("risk,expected", [
    ("", "chuckle"), ("NONE", "chuckle"), ("LOW", "chuckle"),
    ("MEDIUM", ""), ("HIGH", ""), ("CRITICAL", ""), ("SOMETHING_NEW", "")])
def test_only_a_known_low_pii_risk_leaves_the_cue(risk, expected):
    """An unknown risk level is treated as a high one."""
    assert hint(_ctx(sentiment="PLAYFUL", intent_class="SOCIAL", pii_risk=risk)) == expected


def test_a_de_escalation_silences():
    assert hint(_ctx(sentiment="PLAYFUL", intent_class="SOCIAL",
                     emotional_override="frustration_streak")) == ""


@pytest.mark.parametrize("reason", ["human_handoff", "scope_blocked", "pii_blocked",
                                    "needs_clarification"])
def test_a_turn_that_did_not_complete_silences(reason):
    assert hint(_ctx(sentiment="PLAYFUL", intent_class="SOCIAL", stop_reason=reason)) == ""


def test_a_blocked_reply_silences():
    assert hint(_ctx(sentiment="PLAYFUL", intent_class="SOCIAL", blocked=True)) == ""


# ── the predicate the caller supplies ─────────────────────────────────────

def test_a_retried_turn_that_wrote_still_gets_its_cue():
    """The surviving attempt says "no side effect" (`_ctx` always does); the turn did write."""
    ctx = _ctx(sentiment="POSITIVE", goal_status="COMPLETED", calls=[_call()])
    assert ctx.ego_result.has_side_effects is False
    assert hint(ctx) == "chuckle"


def test_the_predicate_has_no_default():
    with pytest.raises(TypeError):
        emotion_hint(_ctx())  # type: ignore[call-arg]


@pytest.mark.parametrize("survivor,expected", [(True, "chuckle"), (False, "")])
def test_a_predicate_that_raises_falls_back_to_the_surviving_attempt(survivor, expected):
    def broken(_ctx):
        raise AttributeError("partial turn")

    ctx = _ctx(sentiment="POSITIVE", goal_status="COMPLETED")
    ctx.ego_result.has_side_effects = survivor
    assert hint(ctx, broken) == expected


# ── defensive on a partial turn ───────────────────────────────────────────

@pytest.mark.parametrize("partial", [object(), SimpleNamespace(intent=None),
                                     SimpleNamespace(intent=SimpleNamespace(sentiment=None))],
                         ids=["bare-object", "no-intent", "no-sentiment"])
def test_a_partial_turn_is_plain(partial):
    assert hint(partial) == ""

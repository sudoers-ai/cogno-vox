"""HOW the reply is spoken — derived from the same list that produced the TEXT.

The one design choice worth stating twice: the somber signals STEER this, they do not switch it
off. A laugh at an upset person has no gentler version and is blocked outright; a delivery does
have one, and the upset person is exactly who should be read to slowly.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cogno_vox import delivery_profile, sanitize_delivery, will_speak


def _call(ok=True, side_effect=True):
    return SimpleNamespace(tool="book", ok=ok, side_effect=side_effect)


def wrote(ctx):
    """The caller's predicate: reads the TURN's calls, never the surviving attempt's summary."""
    return any(c.ok and c.side_effect for c in ctx.turn_executions)


def turn(adjustments=(), *, goal="", calls=(), stop="completed", blocked=False,
         sentiment="NEUTRAL"):
    return SimpleNamespace(
        superego_result=SimpleNamespace(adjustments=list(adjustments), blocked=blocked),
        intent=SimpleNamespace(sentiment=sentiment),
        id_result=SimpleNamespace(goal_status=goal),
        ego_result=SimpleNamespace(has_side_effects=False),
        turn_executions=list(calls),
        stop_reason=stop)


def shape(ctx, predicate=wrote):
    return delivery_profile(ctx, wrote_for_the_contact=predicate)


# ── the persona's modulated trait is the identity ─────────────────────────

@pytest.mark.parametrize("token,style", [
    ("trait:warm", "warm"), ("trait:reserved", "reserved"), ("trait:empathetic", "empathetic"),
    ("tone:empathetic", "empathetic"), ("tone:playful", "warm"), ("tone:engaging", "warm"),
    ("style:warm", "warm")])
def test_a_trait_or_a_tone_hint_sets_the_style(token, style):
    assert shape(turn([token])) == {"style": style}


def test_a_creative_task_says_nothing_about_how_to_speak_it():
    assert shape(turn(["style:creative"])) == {}


def test_the_trait_wins_over_the_turns_tone_hint():
    assert shape(turn(["trait:reserved", "tone:playful"]))["style"] == "reserved"


# ── the somber signals STEER, they do not mute ────────────────────────────

@pytest.mark.parametrize("signal", ["pii:risk_high", "override:sustained_frustration"])
def test_a_somber_turn_is_slow_and_low_but_still_shaped(signal):
    assert shape(turn([signal, "trait:warm"])) == {
        "style": "empathetic", "pace": "slow", "energy": "low"}


@pytest.mark.parametrize("sentiment", ["FRUSTRATED", "NEGATIVE"])
def test_an_upset_person_is_never_read_warmly(sentiment):
    """The adjustments carry no somber token for either sentiment, so it is read off the turn."""
    assert shape(turn(["trait:warm"], sentiment=sentiment)) == {
        "style": "empathetic", "pace": "slow", "energy": "low"}


def test_a_reserved_persona_stays_reserved_on_a_somber_turn():
    assert shape(turn(["trait:reserved", "pii:risk_high"]))["style"] == "reserved"


@pytest.mark.parametrize("state", [{"stop": "human_handoff"}, {"blocked": True}])
def test_a_blocked_or_handed_off_turn_is_sober(state):
    assert shape(turn(["trait:warm"], **state)) == {
        "style": "empathetic", "pace": "slow", "energy": "low"}


# ── urgency and achievement ───────────────────────────────────────────────

@pytest.mark.parametrize("pressed", [turn(["tone:direct"]), turn(sentiment="URGENT")])
def test_a_pressed_person_is_read_fast(pressed):
    assert shape(pressed) == {"pace": "fast"}


def test_somberness_outranks_urgency_for_pace():
    both = turn(["override:sustained_frustration", "tone:direct"], sentiment="URGENT")
    assert shape(both)["pace"] == "slow"


def test_something_real_getting_done_lifts_the_voice():
    """The surviving attempt says "no side effect" (`turn` always does); the turn did write."""
    done = turn(["trait:warm"], goal="COMPLETED", calls=[_call()])
    assert done.ego_result.has_side_effects is False
    assert shape(done) == {"style": "warm", "energy": "high"}


@pytest.mark.parametrize("quiet", [
    turn(goal="COMPLETED"), turn(goal="COMPLETED", calls=[_call(ok=False)]),
    turn(goal="ACTIVE", calls=[_call()])])
def test_nothing_done_is_not_celebrated(quiet):
    assert shape(quiet) == {}


def test_urgency_outranks_celebration():
    assert shape(turn(["tone:direct"], goal="COMPLETED", calls=[_call()])) == {"pace": "fast"}


# ── the predicate the caller supplies ─────────────────────────────────────

def test_the_predicate_has_no_default():
    with pytest.raises(TypeError):
        delivery_profile(turn())  # type: ignore[call-arg]


@pytest.mark.parametrize("survivor,expected", [(True, {"energy": "high"}), (False, {})])
def test_a_predicate_that_raises_falls_back_to_the_surviving_attempt(survivor, expected):
    def broken(_ctx):
        raise AttributeError("partial turn")

    ctx = turn(goal="COMPLETED")
    ctx.ego_result.has_side_effects = survivor
    assert shape(ctx, broken) == expected


# ── nothing to say, and nothing to break ──────────────────────────────────

@pytest.mark.parametrize("partial", [
    turn(),
    SimpleNamespace(),
    SimpleNamespace(superego_result=None),
    SimpleNamespace(superego_result=SimpleNamespace()),
    SimpleNamespace(superego_result=SimpleNamespace(adjustments=None)),
    SimpleNamespace(superego_result=SimpleNamespace(adjustments="trait:warm")),   # a bare string
    SimpleNamespace(superego_result=SimpleNamespace(adjustments=7)),
    SimpleNamespace(superego_result=SimpleNamespace(adjustments=[None, 3]))])
def test_a_partial_turn_shapes_nothing(partial):
    assert shape(partial) == {}


@pytest.mark.parametrize("ctx", [
    turn(["trait:warm"]), turn(["trait:reserved"], sentiment="URGENT"),
    turn(["tone:empathetic", "pii:risk_high"]),
    turn(["trait:warm"], goal="COMPLETED", calls=[_call()])])
def test_every_axis_it_produces_is_one_the_library_renders(ctx):
    raw = shape(ctx)
    profile, dropped = sanitize_delivery(raw)
    assert dropped == []
    assert {axis: getattr(profile, axis) for axis in raw} == raw


# ── will_speak: the one answer both sides of the turn read ────────────────

@pytest.mark.parametrize("input_was_audio,text_only,expected", [
    (True, False, True),    # a voice note in, a persona that may speak → spoken
    (True, True, False),    # text-only wins over the audio
    (False, False, False),  # a typed message is answered in text
    (False, True, False)])
def test_will_speak_truth_table(input_was_audio, text_only, expected):
    assert will_speak(input_was_audio=input_was_audio, text_only=text_only) is expected


def test_will_speak_is_keyword_only_and_boolean():
    with pytest.raises(TypeError):
        will_speak(True, False)  # type: ignore[misc]
    assert will_speak(input_was_audio=1, text_only=0) is True       # type: ignore[arg-type]
    assert will_speak(input_was_audio="", text_only="") is False    # type: ignore[arg-type]

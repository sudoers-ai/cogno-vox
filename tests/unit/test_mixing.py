"""cogno_vox.mixing: the mix, the join and the voice filter.

Most tests run REAL processes, but not the real tool: small shell scripts stand in for ``ffmpeg`` and
``ffprobe`` and write down what they were given. The ones that measure sound need the real tool and are
skipped without it. Every clip is a tone or silence made here.
"""

from __future__ import annotations

import array
import asyncio
import io
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from cogno_vox import mixing
from cogno_vox.mixing import (
    JoinError,
    Mixed,
    MixLevels,
    apply_voice_filter,
    duck_filter,
    join_clips,
    mime_for_format,
    mix_music,
    probe_seconds,
    voice_filter_allowed,
)
from cogno_vox.ports import VoxError

GOOD = {"full": 3, "bed": 1, "voice_gain": 4, "fade_in_s": 4, "duck_s": 5, "rise_s": 8, "fade_out_s": 6}
LEVELS = MixLevels(**GOOD)       # nobody's sound: round numbers, all different, easy to find in a text
WAIT = 60.0                      # a deadline no test reaches, on a slow machine
NAN, INF = float("nan"), float("inf")
HUGE = 10 ** 400                 # an integer no float can hold
CHAIN = "lowpass=f=4000,tremolo=f=5"
# Written out, not read from the module: a shorter list there has to fail here.
READERS = "aac,aiff,amr,caf,flac,matroska,mov,mp3,ogg,w64,wav"
MEASURE = ["-v", "quiet", "-format_whitelist", READERS, "-select_streams", "a:0", "-show_entries",
           "packet=duration:stream=time_base:format=duration", "-of", "csv"]
CONTAINERS = ("opus", "ogg", "mp3", "wav", "flac", "m4a", "aac", "webm")

needs_tool = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg/ffprobe not installed")


# ── the stand-ins ─────────────────────────────────────────────────────────────────────────────────────
class Bench:
    """A PATH with only the scripts a test puts there, a music file and a work folder."""

    def __init__(self, root: Path) -> None:
        self.bin, self.notes, self.work = root / "bin", root / "notes", root / "work"
        self.bin.mkdir()
        self.notes.mkdir()
        self.music = root / "bed.mp3"
        self.music.write_bytes(b"MUSIC")

    def tool(self, name: str, does: str) -> None:
        script = self.bin / name
        script.write_text(f"""#!/bin/sh
printf '%s\\n' "$@" > '{self.notes}/{name}.args'
printf '%s\\n' "$@" '' >> '{self.notes}/{name}.calls'
/usr/bin/env > '{self.notes}/{name}.env'
pwd > '{self.notes}/{name}.cwd'
echo $$ > '{self.notes}/{name}.pid'
asked="$*"
long() {{       # the header's seconds, then the thousandths of a second of each packet
    case "$asked" in *packet=*) ;; *) echo "$1"; return;; esac
    header="$1"; shift
    for ticks; do echo "packet,$ticks"; done
    printf 'stream,1/1000\\n\\nformat,%s\\n' "$header"
}}
for last; do :; done
{does}
""")
        script.chmod(0o755)

    def args(self, name: str = "ffmpeg") -> "list[str]":
        return (self.notes / f"{name}.args").read_text().splitlines()

    def calls(self, name: str) -> "list[list[str]]":
        return [call.splitlines() for call in (self.notes / f"{name}.calls").read_text().split("\n\n") if call]

    def note(self, name: str) -> str:
        return (self.notes / name).read_text().strip()

    def ran(self, name: str = "ffmpeg") -> bool:
        return (self.notes / f"{name}.args").exists()

    def left(self) -> "list[Path]":
        return list(self.work.rglob("*")) if self.work.exists() else []


@pytest.fixture
def bench(tmp_path, monkeypatch):
    it = Bench(tmp_path)
    it.tool("ffprobe", """case "$last" in */joined.*) long 900 900000;;
        */mix.*) long 57.0 56000 500;; *) long 7.0 3000 4000;; esac""")
    it.tool("ffmpeg", """printf 'DONE' > "$last" """)
    monkeypatch.setenv("PATH", str(it.bin))
    return it


def mix(bench, voice=b"VOICE", fmt="opus", **changes):
    asked = {"music_path": str(bench.music), "intro_s": 20, "outro_s": 30, "levels": LEVELS, "timeout_s": WAIT,
             "work_dir": bench.work, **changes}
    return mix_music(voice, fmt, asked.pop("music_path"), **asked)


def treat(bench, voice=b"VOICE", fmt="opus", chain=CHAIN, **changes):
    return apply_voice_filter(voice, fmt, chain, **{"timeout_s": WAIT, "work_dir": bench.work, **changes})


def join(bench, clips=(b"ONE", b"TWO"), fmt="opus", **changes):
    return join_clips(clips, fmt, **{"gap_s": 4, "sample_rate": 16000, "timeout_s": WAIT,
                                     "work_dir": bench.work, **changes})


async def join_reason(bench, *args, **changes):
    with pytest.raises(JoinError) as caught:
        await join(bench, *args, **changes)
    assert caught.value.__context__ is None and str(caught.value) == caught.value.reason
    assert caught.value.index is None
    return caught.value.reason


# ── the levels ────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("field", list(GOOD))
@pytest.mark.parametrize("value", [-0.1, NAN, INF, HUGE, True, None, "1", 700],
                         ids=["negative", "nan", "infinity", "huge", "bool", "none", "text", "too-high"])
def test_a_level_that_is_not_a_plain_number_is_refused(field, value):
    with pytest.raises(ValueError, match=f"^{field} must be"):
        MixLevels(**{**GOOD, field: value})


@pytest.mark.parametrize("field", list(GOOD))
def test_every_level_is_required(field):
    """The library has no sound of its own: a number nobody chose is refused, not filled in."""
    with pytest.raises(TypeError, match=field):
        MixLevels(**{name: value for name, value in GOOD.items() if name != field})


def test_the_bounds_of_a_level_are_the_documented_ones():
    lengths = ("fade_in_s", "duck_s", "rise_s", "fade_out_s")
    MixLevels(full=10, bed=10, voice_gain=10, **dict.fromkeys(lengths, 600))
    MixLevels(full=0, bed=0, voice_gain=0.01, **dict.fromkeys(lengths, 0))
    with pytest.raises(ValueError, match="full must be a number from 0 to 10$"):
        MixLevels(**{**GOOD, "full": 10.1})
    with pytest.raises(ValueError, match="rise_s must be a number from 0 to 600$"):
        MixLevels(**{**GOOD, "rise_s": 600.1})
    with pytest.raises(FrozenInstanceError):
        LEVELS.bed = 9  # type: ignore[misc]            # the numbers checked are the numbers used


def test_the_voice_is_never_silenced_and_the_bed_is_never_the_loud_part():
    with pytest.raises(ValueError, match="^voice_gain must be above zero$"):
        MixLevels(**{**GOOD, "voice_gain": 0})
    with pytest.raises(ValueError, match="^bed must not be above full$"):
        MixLevels(**{**GOOD, "bed": 3.1})


# ── the mix, as text ──────────────────────────────────────────────────────────────────────────────────
def test_the_whole_mix_text():
    # enters at 20, leaves at 27, ends at 57
    assert duck_filter(20, 30, 7, levels=LEVELS) == (
        "[1:a]atrim=0:57,volume='if(lt(t,15),3,if(lt(t,20),3-2*(t-15)/5,if(lt(t,27),1,"
        "if(lt(t,35),1+2*(t-27)/8,3))))':eval=frame,afade=t=in:st=0:d=4,"
        "afade=t=out:st=51:d=6[music];[0:a]adelay=20000:all=1,volume=4[voice];"
        "[voice][music]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[out]")


@pytest.mark.parametrize("field, before, after", [
    ("fade_in_s", "afade=t=in:st=0:d=4,", "afade=t=in:st=0:d=9,"),
    ("fade_out_s", "afade=t=out:st=51:d=6[", "afade=t=out:st=48:d=9["),
    ("duck_s", "if(lt(t,15),3,if(lt(t,20),3-2*(t-15)/5,", "if(lt(t,11),3,if(lt(t,20),3-2*(t-11)/9,"),
    ("rise_s", "if(lt(t,35),1+2*(t-27)/8,3)", "if(lt(t,36),1+2*(t-27)/9,3)")])
def test_each_stretch_is_set_by_its_own_number_and_by_no_other(field, before, after):
    text = duck_filter(20, 30, 7, levels=LEVELS)
    assert text.count(before) == 1
    assert duck_filter(20, 30, 7, levels=MixLevels(**{**GOOD, field: 9})) == text.replace(before, after)


def test_a_stretch_shorter_than_its_fade_shortens_the_fade():
    text = duck_filter(2, 3, 7, levels=LEVELS)
    assert "volume='if(lt(t,2),3-2*(t-0)/2,if(lt(t,9),1,if(lt(t,12),1+2*(t-9)/3,3)))'" in text
    assert "afade=t=in:st=0:d=2," in text and "afade=t=out:st=9:d=3[music]" in text


def test_the_shortest_stretches_of_the_text_are_still_there():
    short = MixLevels(full=3, bed=1, voice_gain=1, fade_in_s=0.25, duck_s=5, rise_s=0.25, fade_out_s=0.5)
    text = duck_filter(5.5, 0.5, 7, levels=short)
    assert text.startswith("[1:a]atrim=0:13,volume='if(lt(t,0.5),3,if(lt(t,5.5),3-2*(t-0.5)/5,if(lt(t,12.5),1,"
                           "if(lt(t,12.75),1+2*(t-12.5)/0.25,3))))':eval=frame,"
                           "afade=t=in:st=0:d=0.25,afade=t=out:st=12.5:d=0.5[music];")
    text = duck_filter(0.5, 0, 0.25, levels=LEVELS)
    assert text.startswith("[1:a]atrim=0:0.75,volume='if(lt(t,0.5),3-2*(t-0)/0.5,if(lt(t,0.75),1,3))'"
                           ":eval=frame,afade=t=in:st=0:d=0.5[music];")


@pytest.mark.parametrize("none", [0, -4], ids=["zero", "negative"])
def test_no_opening_or_no_closing_drops_its_stretch(none):
    no_opening = duck_filter(none, 30, 7, levels=LEVELS)
    assert no_opening.startswith("[1:a]atrim=0:37,volume='if(lt(t,7),1,if(lt(t,15),")
    assert "afade=t=in:st=0:d=4," in no_opening and "adelay=0:all=1" in no_opening
    no_closing = duck_filter(20, none, 7, levels=LEVELS)
    assert "if(lt(t,27),1,3)))':eval=frame,afade=t=in:st=0:d=4[music]" in no_closing
    assert duck_filter(20, 30, none, levels=LEVELS).startswith("[1:a]atrim=0:50,")


def test_no_fade_and_no_slide_leaves_no_fade_in_the_text():
    flat = MixLevels(full=3, bed=1, voice_gain=1, fade_in_s=0, duck_s=0, rise_s=0, fade_out_s=0)
    text = duck_filter(20, 30, 7, levels=flat)
    assert text.startswith("[1:a]atrim=0:57,volume='if(lt(t,20),3,if(lt(t,27),1,3))':eval=frame[music];")


@pytest.mark.parametrize("bad", [NAN, INF, -INF, HUGE, "3", None, True, 1e306],
                         ids=["nan", "infinity", "minus-infinity", "huge", "text", "none", "bool", "overflow"])
def test_a_length_that_is_not_a_finite_number_is_refused(bad):
    for lengths in ((bad, 30, 7), (20, bad, 7), (20, 30, bad)):
        with pytest.raises(ValueError, match="length"):
            duck_filter(*lengths, levels=LEVELS)


# ── mix_music ─────────────────────────────────────────────────────────────────────────────────────────
async def test_the_mix_runs_the_tool_once_with_a_list_and_comes_back_whole(bench, caplog):
    out = await mix(bench)
    assert out == Mixed(b"DONE", "opus", 56.5, True, "")       # as measured, not 20 + 7 + 30
    args = bench.args()
    folder = Path(bench.note("ffmpeg.cwd"))
    assert args == [
        "-nostdin", "-v", "quiet", "-y", "-abort_on", "empty_output",
        "-format_whitelist", READERS, "-i", f"{folder}/voice.opus",
        "-stream_loop", "-1", "-format_whitelist", READERS, "-i", str(bench.music),
        "-filter_complex", duck_filter(20, 30, 7, levels=LEVELS), "-map", "[out]",
        "-vn", "-fs", str(64 * 1024 * 1024), f"{folder}/mix.opus"]
    assert bench.calls("ffprobe") == [                  # what goes in, then what came out
        [*MEASURE, path] for path in (f"{folder}/voice.opus", str(bench.music), f"{folder}/mix.opus")]
    assert folder.parent == bench.work and folder.name.startswith("cogno-vox-mix-") and bench.left() == []
    assert caplog.records == []


async def test_the_voice_reaches_the_tool_byte_for_byte(bench):
    bench.tool("ffmpeg", """/bin/cat voice.opus > "$last" """)
    assert (await mix(bench, voice=b"\x00\xffclip\n")).audio == b"\x00\xffclip\n"
    assert (await mix(bench, voice=bytearray(b"clip"))).audio == b"clip"


async def test_a_negative_stretch_counts_as_none(bench):
    for none, meant in (({"intro_s": -3}, (0, 30, 7)), ({"outro_s": -3}, (20, 0, 7))):
        assert (await mix(bench, **none)).mixed is True
        assert duck_filter(*meant, levels=LEVELS) in bench.args()


@pytest.mark.parametrize("nothing", [
    {"music_path": ""}, {"music_path": None}, {"intro_s": 0, "outro_s": 0}, {"intro_s": -1, "outro_s": 0.0}],
    ids=["no-path", "none-path", "no-stretch", "negative-stretch"])
async def test_nothing_asked_is_an_answer_and_not_a_problem(bench, caplog, nothing):
    assert await mix(bench, **nothing) == Mixed(b"VOICE", "opus", None, False, "no_music")
    assert not bench.ran("ffprobe") and not bench.work.exists() and caplog.records == []


async def test_only_an_opening_or_only_a_closing_is_still_a_mix(bench):
    for none, meant in (({"intro_s": 0}, (0, 30, 7)), ({"outro_s": 0}, (20, 0, 7))):
        assert (await mix(bench, **none)).mixed is True
        assert duck_filter(*meant, levels=LEVELS) in bench.args()


@pytest.mark.parametrize("does, seconds", [("long 57.0 3000", 3.0), ("long 57.0 250", 0.25),
                                           ("long 480.2 57000 6", 57.006)],
                         ids=["shorter", "the-shortest", "a-wrong-header"])
async def test_the_seconds_of_a_mix_are_the_ones_in_the_clip(bench, does, seconds):
    says_of_the_output(bench, does)
    out = await mix(bench)
    assert out.mixed is True and out.seconds == pytest.approx(seconds)


@pytest.mark.parametrize("wrong, reason", [
    ({"voice": b""}, "no_audio"), ({"voice": "text"}, "no_audio"), ({"voice": None}, "no_audio"),
    ({"fmt": "bin"}, "bad_format"), ({"fmt": ""}, "bad_format"), ({"fmt": None}, "bad_format"),
    ({"fmt": "m3u8"}, "bad_format"), ({"fmt": "opus/../../x"}, "bad_format"), ({"fmt": " opus"}, "bad_format"),
    ({"intro_s": NAN}, "bad_length"), ({"outro_s": INF}, "bad_length"), ({"intro_s": HUGE}, "bad_length"),
    ({"outro_s": "5"}, "bad_length"), ({"intro_s": True}, "bad_length"), ({"outro_s": None}, "bad_length"),
    ({"intro_s": 600.5}, "over_limit"), ({"max_seconds": 10}, "over_limit"), ({"max_seconds": 0}, "over_limit"),
    ({"max_bytes": 4}, "over_limit"),
    ({"music_path": "/nowhere/bed.mp3"}, "bad_music"), ({"music_path": "http://example.org/a.mp3"}, "bad_music"),
    ({"music_path": "concat:a|b"}, "bad_music"), ({"music_path": "a\x00b"}, "bad_music"),
    ({"music_path": 7}, "bad_music"), ({"music_path": "/"}, "bad_music")],
    ids=lambda value: value if isinstance(value, str) else "-".join(f"{k}={str(v)[:12]!r}" for k, v in value.items()))
async def test_a_wrong_input_gives_the_voice_back_before_any_process(bench, caplog, wrong, reason):
    out = await mix(bench, **wrong)
    given = {"voice": b"VOICE", "fmt": "opus", **wrong}
    assert out == Mixed(given["voice"], given["fmt"], None, False, reason)
    assert not bench.ran("ffprobe") and not bench.ran()
    assert [r.getMessage() for r in caplog.records] == [f"stage=MIX event=mix_degraded reason={reason} detail=-"]


async def test_the_limits_are_inclusive(bench):
    assert (await mix(bench, intro_s=600)).mixed is True
    assert (await mix(bench, max_seconds=57)).mixed is True
    assert (await mix(bench, max_seconds=56.9)).reason == "over_limit"      # only the voice says so
    assert (await mix(bench, max_bytes=5)).mixed is True


async def test_the_default_ceilings_are_the_documented_ones(bench):
    assert (mixing.MAX_BYTES, mixing.MAX_SECONDS, mixing.MAX_INTRO_S, mixing.MAX_CLIPS, mixing.MAX_TIMEOUT_S,
            mixing.MAX_GAIN, mixing.MIN_GAP_S, mixing.MIN_OUTPUT_S, mixing.MIN_JOIN_SHARE) == (
                64 * 1024 * 1024, 3600, 600, 64, 3600, 10, 0.001, 0.25, 0.9)
    bench.tool("ffprobe", "long 3550 3550000")
    assert (await mix(bench)).mixed is True                     # 20 + 3550 + 30
    bench.tool("ffprobe", "long 3550.5 3550500")
    assert (await mix(bench)).reason == "over_limit"


async def test_music_is_a_regular_file_even_when_the_path_is_relative_or_a_path_object(bench, monkeypatch):
    monkeypatch.chdir(bench.music.parent)
    assert (await mix(bench, music_path=bench.music)).mixed is True
    assert (await mix(bench, music_path="bed.mp3")).mixed is True
    assert bench.args()[bench.args().index("-stream_loop") + 5] == str(bench.music)
    assert (await mix(bench, music_path=str(bench.bin))).reason == "bad_music"       # a folder


@pytest.mark.parametrize("missing", ["ffmpeg", "ffprobe"])
async def test_without_the_tool_the_voice_goes_out_alone(bench, caplog, missing):
    (bench.bin / missing).unlink()
    assert await mix(bench) == Mixed(b"VOICE", "opus", None, False, "no_tool")
    assert bench.left() == [] and "reason=no_tool" in caplog.text
    assert not bench.ran() and not bench.ran("ffprobe")


NOTHING = ["long N/A", "long ''", "long nan 7000", "long inf 7000", "long -1 7000", "long 0.0 7000",
           "long 0x1p3 7000", "long 7.0", "long 7.0 0", "echo 7.0", "exit 1"]


@pytest.mark.parametrize("does", NOTHING)
@pytest.mark.parametrize("which, reason", [("*/voice.*", "unreadable"), ("*/bed.mp3", "bad_music")],
                         ids=["voice", "music"])
async def test_a_voice_or_a_music_with_nothing_in_it_is_not_mixed(bench, caplog, which, reason, does):
    """The tool mixes a header in as if it were a clip, and exits 0 with half of the mix."""
    bench.tool("ffprobe", f"""case "$last" in {which}) {does};; *) long 7.0 7000;; esac""")
    assert await mix(bench) == Mixed(b"VOICE", "opus", None, False, reason)
    assert not bench.ran() and bench.left() == []
    assert [r.getMessage() for r in caplog.records] == [f"stage=MIX event=mix_degraded reason={reason} detail=-"]


async def test_time_that_ends_while_the_music_is_measured_is_not_the_fault_of_the_music(bench):
    bench.tool("ffprobe", """case "$last" in */bed.mp3) exec /bin/sleep 45;; *) long 7.0 7000;; esac""")
    assert (await mix(bench, timeout_s=1.25)).reason == "timeout"


@pytest.mark.parametrize("does, reason, detail", [
    ("echo '/secret/place' >&2; exit 3", "failed", "exit:3"),
    ("printf 'PART' > \"$last\"; exit 1", "failed", "exit:1"),
    (": > \"$last\"", "empty", "-"),
    (":", "failed", "FileNotFoundError"),
    ("kill -9 $$", "failed", "exit:-9")], ids=["exit", "half-a-file", "empty", "no-file", "killed"])
async def test_a_tool_that_fails_never_costs_the_voice_and_its_words_are_not_logged(bench, caplog, does, reason,
                                                                                  detail):
    bench.tool("ffmpeg", does)
    with caplog.at_level(logging.DEBUG):
        assert await mix(bench) == Mixed(b"VOICE", "opus", None, False, reason)
        assert (await treat(bench))[1:] == (False, reason)
        assert await join_reason(bench) == reason
    assert [r.getMessage() for r in caplog.records if r.name == "cogno_vox.mixing"] == [
        f"stage=MIX event={name} reason={reason} detail={detail}"
        for name in ("mix_degraded", "voice_filter_degraded", "clip_join_failed")]
    assert {r.levelno for r in caplog.records if r.name == "cogno_vox.mixing"} == {logging.WARNING}
    assert bench.left() == []


def says_of_the_output(bench, does: str) -> None:
    """A probe that knows the clips that go in and has ``does`` to say of the one that comes out."""
    bench.tool("ffprobe", f"""case "$last" in */voice.*|*/bed.*|*/clip*.*) long 0.1 100;; *) {does};; esac""")


@pytest.mark.parametrize("does, reason, detail", [
    ("long N/A", "empty", "-"), ("long 0.000000", "empty", "-"), ("long 0.249 249", "empty", "-"),
    ("long 7.0", "empty", "-"), ("long 7.0 249", "empty", "-"), ("echo", "empty", "-"),
    ("exit 1", "failed", "exit:1")],
    ids=["no-length", "zero", "only-padding", "a-promise", "a-longer-promise", "no-answer", "not-audio"])
async def test_a_header_with_nothing_behind_it_is_a_failure_whatever_the_exit_code(bench, caplog, does, reason,
                                                                                  detail):
    says_of_the_output(bench, does)                     # the tool itself says it went well and wrote a file
    assert await mix(bench) == Mixed(b"VOICE", "opus", None, False, reason)
    assert await treat(bench) == (b"VOICE", False, reason)
    assert await join_reason(bench) == reason
    assert [r.getMessage() for r in caplog.records] == [
        f"stage=MIX event={name} reason={reason} detail={detail}"
        for name in ("mix_degraded", "voice_filter_degraded", "clip_join_failed")]
    assert bench.left() == []


async def test_the_shortest_clip_that_is_a_clip(bench):
    says_of_the_output(bench, "long 0.25 250")
    assert (await mix(bench)).mixed is True and (await treat(bench)).applied is True
    assert await join(bench, gap_s=0) == b"DONE"


async def test_a_clip_that_reaches_the_ceiling_is_a_cut_clip_and_is_refused(bench):
    bench.tool("ffmpeg", """printf '12345678' > "$last" """)
    assert (await mix(bench, max_bytes=9)).audio == b"12345678"
    assert bench.args()[-2] == "9"
    assert (await mix(bench, max_bytes=8)).reason == "over_limit"
    assert (await treat(bench, max_bytes=8)).reason == "over_limit"
    assert await join_reason(bench, max_bytes=8) == "over_limit"


# ── the deadline, the thread, the folder, the environment ─────────────────────────────────────────────
def gone(pid: int) -> bool:
    """Whether a process is dead. One whose parent died first is a zombie until the system collects it."""
    try:
        os.kill(pid, 0)
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except ProcessLookupError:
        return True
    except FileNotFoundError:           # collected in between, or a system without /proc
        return Path("/proc/self").exists()
    return state == "Z"


def ends_soon(pid: int) -> bool:
    until = time.monotonic() + 10
    while time.monotonic() < until:
        if gone(pid):
            return True
        time.sleep(0.02)
    return False


async def probe(bench, **changes):
    return await probe_seconds(bench.music, **{"timeout_s": WAIT, **changes})


CALLS = {
    "mix": (mix, Mixed(b"VOICE", "opus", None, False, "timeout")),
    "filter": (treat, (b"VOICE", False, "timeout")),
    "join": (join_reason, "timeout"),
    "probe": (probe, None),
}


@pytest.mark.parametrize("name", list(CALLS))
async def test_a_tool_that_hangs_is_killed_at_the_deadline_and_the_loop_stays_free(bench, monkeypatch, name):
    call, answer = CALLS[name]
    tool = "ffprobe" if name == "probe" else "ffmpeg"
    bench.tool(tool, "exec /bin/sleep 45")
    turns, going, threads, real = 0, True, set(), mixing._execute

    def execute(argv, **how):
        threads.add(threading.get_ident())
        return real(argv, **how)

    async def others():
        nonlocal turns
        while going:
            turns += 1
            await asyncio.sleep(0.02)

    monkeypatch.setattr(mixing, "_execute", execute)
    beside = asyncio.create_task(others())
    started = time.monotonic()
    out = await call(bench, timeout_s=1.25)
    took, going = time.monotonic() - started, False
    await beside
    assert out == answer
    assert took < 20 and turns > 5
    assert threads and threading.get_ident() not in threads         # the work was never on the loop's thread
    assert ends_soon(int(bench.note(f"{tool}.pid"))) and bench.left() == []


async def test_the_deadline_covers_the_whole_call_and_not_each_process(bench, monkeypatch):
    clock, allowed = [100.0], []
    monkeypatch.setattr(mixing.time, "monotonic", lambda: clock[0])

    def execute(argv, *, cwd, env, job):
        allowed.append(job.left())
        clock[0] += 3
        if job.left() == 0:
            return None, ""
        if "ffprobe" not in argv[0]:
            Path(argv[-1]).write_bytes(b"DONE")
        return 0, "packet,7000\nstream,1/1000\nformat,7.0\n"

    monkeypatch.setattr(mixing, "_execute", execute)
    assert (await mix(bench, timeout_s=13)).mixed is True
    assert allowed == [13, 10, 7, 4]                                    # the voice, the music, the mix, the clip
    assert (await mix(bench, timeout_s=3)).reason == "timeout"          # spent by the first process
    assert (await mix(bench, timeout_s=6.5)).reason == "timeout"        # half a second was still time
    assert allowed == [13, 10, 7, 4, 3, 6.5, 3.5, 0.5]


async def test_no_process_starts_when_the_time_is_over(bench, monkeypatch):
    monkeypatch.setattr(mixing, "_execute", lambda *a, **k: pytest.fail("started"))
    job = mixing._Job(1)
    job.until = time.monotonic() - 1
    with pytest.raises(mixing._Stop):
        mixing._run(job, "ffmpeg", [], cwd="/")
    assert (job.reason, job.detail) == ("timeout", "-")
    job = mixing._Job(WAIT)
    job.dropped.set()
    with pytest.raises(mixing._Stop):
        mixing._run(job, "ffmpeg", [], cwd="/")
    assert (job.reason, job.detail) == ("failed", "cancelled")


# A wrapper on PATH: it starts the real tool as a child, writes down who that is, and waits for it.
WRAPPER = """/bin/sleep 45 &
echo $! > '{notes}/child.new' && /bin/mv '{notes}/child.new' '{notes}/child.pid'
wait"""


def test_the_deadline_ends_the_tool_and_what_it_started(bench):
    bench.tool("ffmpeg", WRAPPER.format(notes=bench.notes))
    started = time.monotonic()
    assert asyncio.run(mix(bench, timeout_s=1.25)).reason == "timeout"
    assert time.monotonic() - started < 20              # and not the child's 45 seconds
    assert ends_soon(int(bench.note("ffmpeg.pid"))) and ends_soon(int(bench.note("child.pid")))
    assert bench.left() == []


@pytest.mark.parametrize("call, event", [(mix, "mix_degraded"), (treat, "voice_filter_degraded"),
                                         (join, "clip_join_failed")], ids=["mix", "filter", "join"])
def test_a_cancelled_call_ends_the_tool_and_what_it_started_at_once(bench, caplog, call, event):
    bench.tool("ffmpeg", WRAPPER.format(notes=bench.notes))

    async def run():
        going = asyncio.ensure_future(call(bench))
        while not (bench.notes / "child.pid").exists():
            await asyncio.sleep(0.02)
            assert not going.done()
        going.cancel()
        with pytest.raises(asyncio.CancelledError):
            await going

    started = time.monotonic()
    asyncio.run(run())                  # leaving waits for the thread, which has WAIT seconds on its deadline
    assert time.monotonic() - started < 30
    assert ends_soon(int(bench.note("ffmpeg.pid"))) and ends_soon(int(bench.note("child.pid")))
    assert bench.left() == []
    assert [r.getMessage() for r in caplog.records if r.name == "cogno_vox.mixing"] == [
        f"stage=MIX event={event} reason=failed detail=cancelled"]


@pytest.mark.parametrize("wrong", [0, -1, NAN, INF, HUGE, None, "9", True, 3601],
                         ids=["zero", "negative", "nan", "infinity", "huge", "none", "text", "bool", "too-long"])
async def test_a_deadline_is_a_positive_number_and_never_no_deadline(bench, wrong):
    for call in (mix(bench, timeout_s=wrong), treat(bench, timeout_s=wrong), join(bench, timeout_s=wrong),
                 probe_seconds(bench.music, timeout_s=wrong)):
        with pytest.raises(ValueError, match="^timeout_s must be"):
            await call
    assert not bench.ran("ffprobe") and not bench.ran()


@pytest.mark.parametrize("wrong", [0, -1, None, 2.5, "9", True],
                         ids=["zero", "negative", "none", "float", "text", "bool"])
async def test_a_byte_ceiling_is_a_positive_integer(bench, wrong):
    for call in (mix(bench, max_bytes=wrong), treat(bench, max_bytes=wrong), join(bench, max_bytes=wrong)):
        with pytest.raises(ValueError, match="^max_bytes must be"):
            await call
    assert (await mix(bench, max_bytes=1)).reason == "over_limit"           # the smallest ceiling is a ceiling


@pytest.mark.parametrize("wrong", [-1, NAN, None], ids=["negative", "nan", "none"])
async def test_a_ceiling_of_seconds_is_a_number(bench, wrong):
    with pytest.raises(ValueError, match="^max_seconds must be"):
        await mix(bench, max_seconds=wrong)


async def test_the_tool_inherits_no_secret_and_no_terminal(bench, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "hidden")
    monkeypatch.setenv("FFREPORT", "file=report.log")
    places = ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "SYSTEMROOT")        # where a system keeps its libraries
    for name in places:
        monkeypatch.setenv(name, "/opt/sound/lib")
    streams = []

    class Popen(subprocess.Popen):
        def __init__(self, argv, **how):
            streams.append((how["stdin"], how["stderr"]))
            super().__init__(argv, **how)

    monkeypatch.setattr(mixing.subprocess, "Popen", Popen)
    assert (await mix(bench)).mixed is True
    assert streams == [(subprocess.DEVNULL, subprocess.DEVNULL)] * 4
    for name in ("ffmpeg", "ffprobe"):
        seen = dict(line.split("=", 1) for line in bench.note(f"{name}.env").splitlines())
        assert seen["PATH"] == str(bench.bin) and {seen[place] for place in places} == {"/opt/sound/lib"}
        assert "SOME_API_KEY" not in seen and "FFREPORT" not in seen


async def test_the_work_folder_is_made_when_missing_and_only_the_system_one_by_none(bench, monkeypatch, tmp_path):
    monkeypatch.setattr(mixing.tempfile, "tempdir", str(tmp_path / "system"))
    (tmp_path / "system").mkdir()
    deep = bench.work / "a" / "b"
    assert (await mix(bench, work_dir=str(deep))).mixed is True
    assert Path(bench.note("ffmpeg.cwd")).parent == deep
    assert (await mix(bench, work_dir=None)).mixed is True
    assert Path(bench.note("ffmpeg.cwd")).parent == tmp_path / "system"
    assert (await mix(bench, work_dir="")).reason == "failed"
    assert (await mix(bench, work_dir=bench.music)).reason == "failed"           # a file is not a folder


async def test_a_relative_work_folder_still_reaches_the_tool_as_an_absolute_path(bench, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert (await mix(bench, work_dir="here")).mixed is True
    assert bench.args()[-1].startswith(str(tmp_path / "here"))


async def test_a_tool_found_by_a_relative_path_still_runs_from_the_work_folder(bench, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "bin")
    assert (await mix(bench)).mixed is True


# ── probe_seconds ─────────────────────────────────────────────────────────────────────────────────────
async def test_the_length_of_a_file(bench):
    assert await probe_seconds(bench.music, timeout_s=WAIT) == 7.0
    assert bench.args("ffprobe")[-1] == str(bench.music)
    bench.tool("ffprobe", "echo 0.0")
    assert await probe_seconds(str(bench.music), timeout_s=WAIT) == 0.0        # measured, not unknown


async def test_an_unknown_length_is_none(bench):
    assert await probe_seconds("https://example.org/a.mp3", timeout_s=WAIT) is None
    assert not bench.ran("ffprobe")
    for does in ("echo N/A", "echo -2", "echo inf", "echo 4; exit 1"):
        bench.tool("ffprobe", does)
        assert await probe_seconds(bench.music, timeout_s=WAIT) is None
    (bench.bin / "ffprobe").unlink()
    assert await probe_seconds(bench.music, timeout_s=WAIT) is None


# ── apply_voice_filter ────────────────────────────────────────────────────────────────────────────────
async def test_the_filter_runs_over_the_voice(bench, caplog):
    out = await treat(bench, fmt=".MP3")
    assert out == (b"DONE", True, "")
    folder = bench.note("ffmpeg.cwd")
    assert bench.args() == ["-nostdin", "-v", "quiet", "-y", "-abort_on", "empty_output",
                            "-format_whitelist", READERS, "-i", f"{folder}/voice.mp3", "-af", CHAIN,
                            "-vn", "-fs", str(64 * 1024 * 1024), f"{folder}/filtered.mp3"]
    assert bench.left() == [] and caplog.records == []


@pytest.mark.parametrize("chain", ["", None])
async def test_no_chain_is_the_voice_as_it_is(bench, caplog, chain):
    assert await treat(bench, chain=chain) == (b"VOICE", False, "no_filter")
    assert not bench.ran() and caplog.records == []


@pytest.mark.parametrize("wrong, reason", [
    ({"voice": b""}, "no_audio"), ({"fmt": "bin"}, "bad_format"), ({"max_bytes": 4}, "over_limit"),
    ({"chain": "amovie=/etc/hostname"}, "bad_filter"), ({"chain": 5}, "bad_filter")],
    ids=["empty", "format", "large", "chain", "number"])
async def test_a_wrong_input_gives_the_untreated_voice_back(bench, caplog, wrong, reason):
    assert await treat(bench, **wrong) == (wrong.get("voice", b"VOICE"), False, reason)
    assert not bench.ran()
    assert [r.getMessage() for r in caplog.records] == [
        f"stage=MIX event=voice_filter_degraded reason={reason} detail=-"]


@pytest.mark.parametrize("missing", ["ffmpeg", "ffprobe"])
async def test_without_the_tool_the_voice_goes_out_untreated_and_nothing_is_written(bench, missing):
    (bench.bin / missing).unlink()
    assert await treat(bench) == (b"VOICE", False, "no_tool")
    assert not bench.work.exists()


@pytest.mark.parametrize("chain", [
    "volume=0.5", "volume", "bandpass=f=1000,lowpass=f=4000", "tremolo=f=5:d=1,atempo=2,volume=+6dB",
    "aecho=1:1:500|700:1|1", "silenceremove=start_periods=1:start_threshold=-40dB",
    "volume=" + "1" * 1993])
def test_a_chain_of_known_filters_is_allowed(chain):
    assert voice_filter_allowed(chain) is True


@pytest.mark.parametrize("chain", [
    "", None, 5, b"volume=1", ",", "volume=1,", ",volume=1", "volume=1,,bass=g=2", "volume=1\n", " volume=1",
    "amovie=clip.wav", "ladspa=file=x", "arnndn=m=x", "ametadata=mode=print:file=x", "asendcmd=f=x",
    "sofalizer=sofa=x", "apad", "volume=1,amovie=x", "volume=1;amovie=x", "[in]volume=1", "volume='1'",
    "volume=1\\,2", "volume=/x", "volume@a=1", "Volume=1", "volume=1" + "1" * 1993],
    ids=lambda chain: repr(chain)[:30])
def test_any_other_chain_is_refused(chain):
    assert voice_filter_allowed(chain) is False


# ── join_clips ────────────────────────────────────────────────────────────────────────────────────────
async def test_the_join_keeps_the_order_and_pauses_between_two(bench, caplog):
    assert await join(bench, [b"ONE", b"TWO", b"SIX"], "wav") == b"DONE"
    folder, args = bench.note("ffmpeg.cwd"), bench.args()
    source = ["-format_whitelist", READERS, "-i"]
    shape = "aformat=sample_rates=16000:channel_layouts=mono"
    assert args == ["-nostdin", "-v", "quiet", "-y", "-abort_on", "empty_output",
                    *source, f"{folder}/clip0.wav", *source, f"{folder}/clip1.wav",
                    *source, f"{folder}/clip2.wav", "-filter_complex",
                    f"[0:a]{shape},apad=pad_dur=4[a0];[1:a]{shape},apad=pad_dur=4[a1];[2:a]{shape}[a2];"
                    "[a0][a1][a2]concat=n=3:v=0:a=1[out]", "-map", "[out]",
                    "-vn", "-fs", str(64 * 1024 * 1024), f"{folder}/joined.wav"]
    assert bench.left() == [] and caplog.records == []


async def test_each_clip_is_the_one_it_was(bench):
    bench.tool("ffmpeg", """/bin/cat clip0.opus clip1.opus > "$last" """)
    assert await join(bench, [b"ONE", bytearray(b"TWO")]) == b"ONETWO"


def says_of_the_clips(bench, *each: str, joined: str = "long 900 900000") -> None:
    """A probe with one thing to say of each clip, and one of the clip they become."""
    says = " ".join(f"*/clip{i}.*) {does};;" for i, does in enumerate(each))
    bench.tool("ffprobe", f"""case "$last" in {says} *) {joined};; esac""")


@pytest.mark.parametrize("does", ["long N/A", "long 0.000000", "long 7.0", "long 7.0 0", "long 7.0 N/A",
                                  "long N/A 7000", "echo", "echo 7.0", "exit 1"],
                         ids=["header-only", "zero", "a-promise", "packets-of-nothing", "packets-of-no-length",
                              "no-length-in-the-header", "no-answer", "another-answer", "not-audio"])
@pytest.mark.parametrize("at", [0, 1, 2], ids=["first", "middle", "last"])
async def test_a_clip_with_nothing_in_it_is_refused_by_its_number(bench, caplog, does, at):
    """The tool joins it, loses the clips after it and exits 0: what comes out cannot say what is missing."""
    each = ["long 7.0 7000"] * 3
    each[at] = does
    says_of_the_clips(bench, *each)
    with pytest.raises(JoinError) as caught:
        await join(bench, [b"ONE", b"TWO", b"SIX"])
    assert (caught.value.reason, caught.value.index) == ("unreadable", at)
    assert str(caught.value) == f"unreadable clip:{at}" and caught.value.__context__ is None
    assert [r.getMessage() for r in caplog.records] == [
        f"stage=MIX event=clip_join_failed reason=unreadable detail=clip:{at}"]
    assert not bench.ran() and bench.left() == []


async def test_each_clip_is_measured_before_the_tool_joins_them(bench):
    await join(bench)
    folder = bench.note("ffmpeg.cwd")
    assert bench.calls("ffprobe") == [[*MEASURE, f"{folder}/{name}.opus"] for name in ("clip0", "clip1", "joined")]


@pytest.mark.parametrize("gap, joined, whole", [
    (4, "long 16.2 16200", True), (4, "long 16.199 16199", False), (4, "long 18 7000", False),
    (0, "long 12.6 12600", True), (0, "long 12.599 12599", False), (0.0009, "long 12.6 12600", True)],
    ids=["nine-tenths", "less", "less-than-promised", "no-pause", "no-pause-less", "too-short-a-pause"])
async def test_a_join_that_lost_a_part_is_refused(bench, caplog, gap, joined, whole):
    # 7 seconds of audio in each clip, whatever its header guesses
    says_of_the_clips(bench, "long 48.3 3000 4000", "long 5.4 7000", joined=joined)
    if whole:
        assert await join(bench, gap_s=gap) == b"DONE" and caplog.records == []
    else:
        assert await join_reason(bench, gap_s=gap) == "empty"
        assert [r.getMessage() for r in caplog.records] == [
            "stage=MIX event=clip_join_failed reason=empty detail=-"]
    assert bench.left() == []


async def test_time_that_ends_while_a_clip_is_measured_is_a_timeout_and_not_a_bad_clip(bench):
    says_of_the_clips(bench, "long 7.0 7000", "exec /bin/sleep 45")
    assert await join_reason(bench, timeout_s=1.25) == "timeout"


async def test_no_pause_is_no_filter_because_a_zero_pad_never_ends(bench):
    for gap, there in ((0, False), (0.0009, False), (0.001, True)):
        await join(bench, gap_s=gap)
        assert ("apad" in " ".join(bench.args())) is there


@pytest.mark.parametrize("clips, fmt, reason", [
    ([], "opus", "no_audio"), (None, "opus", "no_audio"), ([b"ONE", b""], "opus", "no_audio"),
    ([b"ONE", None], "opus", "no_audio"), (b"ONE", "opus", "no_audio"), ([b"ONE"], "bin", "bad_format"),
    ([b"x"] * 65, "opus", "over_limit"), (7, "opus", "failed")],
    ids=["no-clip", "none", "an-empty-one", "a-missing-one", "bytes", "format", "too-many", "number"])
async def test_a_join_that_cannot_be_whole_raises(bench, caplog, clips, fmt, reason):
    assert await join_reason(bench, clips, fmt) == reason
    assert not bench.ran() and not bench.work.exists()
    assert f"stage=MIX event=clip_join_failed reason={reason} detail=" in caplog.text


async def test_the_ceilings_of_a_join_count_the_clips_together(bench):
    assert await join(bench, [b"x"] * 64) == b"DONE"
    assert await join(bench, [b"ONE", b"TWO"], max_bytes=6) == b"DONE"
    assert await join_reason(bench, [b"ONE", b"TWO"], max_bytes=5) == "over_limit"


async def test_a_join_without_the_tool_raises_and_writes_nothing(bench):
    (bench.bin / "ffmpeg").unlink()
    assert await join_reason(bench) == "no_tool"
    assert not bench.work.exists()


@pytest.mark.parametrize("wrong", [
    {"gap_s": -1}, {"gap_s": NAN}, {"gap_s": None}, {"gap_s": 601}, {"sample_rate": 0}, {"sample_rate": -8000},
    {"sample_rate": 16000.0}, {"sample_rate": True}, {"sample_rate": None}, {"sample_rate": 192001}],
    ids=lambda wrong: "-".join(f"{k}={v}" for k, v in wrong.items()))
async def test_a_pause_and_a_rate_are_numbers_that_make_sense(bench, wrong):
    with pytest.raises(ValueError, match=f"^{next(iter(wrong))} must be"):
        await join(bench, **wrong)


async def test_the_highest_and_the_lowest_rate(bench):
    for rate in (1, 192000):
        assert await join(bench, sample_rate=rate) == b"DONE"


def test_a_join_error_is_a_vox_error_with_a_known_reason():
    assert issubclass(JoinError, VoxError)
    assert JoinError("timeout").reason == "timeout" and JoinError("timeout").index is None
    assert JoinError("/some/path").reason == "failed" and "/some/path" not in str(JoinError("/some/path"))


# ── small things ──────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("fmt, mime", [
    ("opus", "audio/ogg"), ("ogg", "audio/ogg"), ("mp3", "audio/mpeg"), (".WAV", "audio/wav"),
    ("bin", "application/octet-stream"), ("flac", "application/octet-stream"), ("", "application/octet-stream"),
    (None, "application/octet-stream")])
def test_the_media_type_of_a_clip(fmt, mime):
    assert mime_for_format(fmt) == mime


def test_the_closed_lists_are_these():
    """Written out here because each is a decision: one name less and a clip is refused, one name more and
    the tool may open what a clip points to."""
    assert mixing._DEMUXERS == READERS
    assert mixing.MIX_FORMATS == set(CONTAINERS)
    assert mixing.VOICE_FILTERS == set(
        "acompressor acontrast acrusher adeclick adeclip aecho afade afftdn agate alimiter allpass anlmdn aphaser "
        "aresample asetrate asoftclip atempo atrim bandpass bandreject bass biquad chorus deesser dynaudnorm "
        "equalizer flanger highpass highshelf loudnorm lowpass lowshelf silenceremove speechnorm treble tremolo "
        "vibrato volume".split())
    assert mixing.MIX_REASONS == set(
        "no_music no_filter no_tool no_audio bad_format bad_music bad_length bad_filter over_limit unreadable "
        "timeout empty failed".split())


async def test_every_container_the_mixer_names_is_accepted(bench):
    for fmt in CONTAINERS:
        out = await mix(bench, fmt=fmt)
        assert out.mixed is True and out.fmt == fmt and bench.args()[-1].endswith(f"/mix.{fmt}")


async def test_a_result_shows_its_size_and_never_its_bytes(bench):
    assert repr(await mix(bench)) == "Mixed(audio=<4 bytes>, fmt='opus', seconds=56.5, mixed=True, reason='')"
    assert repr(await treat(bench)) == "Filtered(audio=<4 bytes>, applied=True, reason='')"
    assert "<0 bytes>" in repr(await mix(bench, voice=None))
    assert "<0 bytes>" in repr(await treat(bench, voice=None))


def test_the_logging_document_lists_exactly_the_events_of_the_module():
    root = Path(__file__).resolve().parents[2]
    written = set(re.findall(r"stage=MIX event=([a-z_]+)", Path(mixing.__file__).read_text(encoding="utf-8")))
    section = (root / "LOGGING.md").read_text(encoding="utf-8").split("`cogno_vox.mixing`", 1)[1].split("\n## ")[0]
    assert written == set(re.findall(r"^\| `([a-z_]+)` \|", section, re.M)) and len(written) == 3


# ── the sound, with the real tool ─────────────────────────────────────────────────────────────────────
RATE = 16000


def tone(seconds: float, hertz: float, loud: float = 0.5) -> bytes:
    samples = array.array("h", (int(32767 * loud * math.sin(2 * math.pi * hertz * i / RATE))
                                for i in range(int(seconds * RATE))))
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(RATE)
        clip.writeframes(samples.tobytes())
    return out.getvalue()


def samples_of(clip: bytes) -> "array.array[int]":
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"],
                         input=clip, capture_output=True, check=True).stdout
    return array.array("h", raw)


def loudness(samples, start: float, end: float) -> float:
    part = samples[int(start * RATE):int(end * RATE)]
    return math.sqrt(sum(s * s for s in part) / len(part)) / 32768


@needs_tool
async def test_the_music_is_loud_alone_low_under_the_voice_and_ends_in_silence(tmp_path):
    bed = tmp_path / "bed.wav"
    bed.write_bytes(tone(0.75, 300))                     # shorter than the clip: it repeats
    levels = MixLevels(full=1, bed=0.5, voice_gain=1, fade_in_s=1, duck_s=1, rise_s=1, fade_out_s=1)
    out = await mix_music(tone(2, 1, loud=0), "wav", bed, intro_s=4, outro_s=4, levels=levels, timeout_s=WAIT,
                          work_dir=tmp_path / "work")
    assert out.mixed is True and out.seconds == 10.0
    heard = samples_of(out.audio)
    assert out.seconds == len(heard) / RATE
    alone = 0.5 / math.sqrt(2)
    assert loudness(heard, 1.25, 2.75) == pytest.approx(alone, rel=0.05)
    assert loudness(heard, 4.1, 5.9) == pytest.approx(alone / 2, rel=0.05)
    assert loudness(heard, 7.1, 8.9) == pytest.approx(alone, rel=0.05)
    assert loudness(heard, 9.95, 10) < 0.1 * alone and loudness(heard, 0, 0.05) < 0.1 * alone


@needs_tool
async def test_two_clips_and_the_silence_between_them(tmp_path):
    joined = await join_clips([tone(1, 300), tone(1, 500)], "wav", gap_s=0.5, sample_rate=RATE, timeout_s=WAIT,
                              work_dir=tmp_path)
    heard = samples_of(joined)
    assert abs(len(heard) / RATE - 2.5) < 0.01
    assert loudness(heard, 0.1, 0.85) > 0.25 and loudness(heard, 1.05, 1.45) == 0 and loudness(heard, 1.6, 2.4) > 0.25
    close = await join_clips([tone(1, 300), tone(1, 500)], "wav", gap_s=0, sample_rate=RATE, timeout_s=WAIT)
    assert abs(len(samples_of(close)) / RATE - 2) < 0.01


def header_only(fmt: str, folder: Path) -> bytes:
    """What an encoder leaves when nothing reaches it."""
    path = folder / f"header.{fmt}"
    subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-t", "0", str(path)], input=tone(1, 300), check=True)
    return path.read_bytes()


def encoded(clip: bytes, fmt: str, *how: str) -> bytes:
    """A clip in another container, written to a file so that its header can be completed."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"clip.{fmt}"
        subprocess.run(["ffmpeg", "-v", "error", "-i", "-", *how, str(path)], input=clip, check=True)
        return path.read_bytes()


@needs_tool
@pytest.mark.parametrize("fmt", ["wav", "flac"])
@pytest.mark.parametrize("at", [0, 1, 2], ids=["first", "middle", "last"])
async def test_a_header_among_the_clips_loses_none_in_silence(tmp_path, fmt, at):
    good = encoded(tone(1, 300), fmt)
    clips = [good, good]
    clips.insert(at, header_only(fmt, tmp_path))
    with pytest.raises(JoinError) as caught:
        await join_clips(clips, fmt, gap_s=0.5, sample_rate=RATE, timeout_s=WAIT, work_dir=tmp_path / "work")
    assert (caught.value.reason, caught.value.index) == ("unreadable", at)
    assert list((tmp_path / "work").iterdir()) == []


def promise(clip: bytes) -> bytes:
    """The header of a FLAC clip, which gives the clip's length, without the clip."""
    end = 4                                             # after the mark: blocks, the last one flagged
    while True:
        last, size = clip[end] & 0x80, int.from_bytes(clip[end + 1:end + 4], "big")
        end += 4 + size
        if last:
            return clip[:end]


@needs_tool
async def test_a_header_that_promises_audio_it_does_not_have_is_refused(tmp_path):
    clip, bed = encoded(tone(1, 300), "flac"), tmp_path / "promise.flac"
    empty = promise(clip)
    bed.write_bytes(empty)
    assert await probe_seconds(bed, timeout_s=WAIT) == 1.0
    with pytest.raises(JoinError) as caught:
        await join_clips([clip, empty], "flac", gap_s=0, sample_rate=RATE, timeout_s=WAIT)
    assert (caught.value.reason, caught.value.index) == ("unreadable", 1)
    how = {"intro_s": 1, "outro_s": 1, "levels": LEVELS, "timeout_s": WAIT}
    assert await mix_music(clip, "flac", bed, **how) == Mixed(clip, "flac", None, False, "bad_music")
    bed.write_bytes(clip)
    assert await mix_music(empty, "flac", bed, **how) == Mixed(empty, "flac", None, False, "unreadable")


@needs_tool
@pytest.mark.parametrize("fmt", ["wav", "flac"])
async def test_a_music_that_is_only_a_header_is_not_music(tmp_path, fmt):
    (tmp_path / f"bed.{fmt}").write_bytes(header_only(fmt, tmp_path))
    voice = tone(1, 300)
    assert await mix_music(voice, "wav", tmp_path / f"bed.{fmt}", intro_s=1, outro_s=2, levels=LEVELS,
                           timeout_s=WAIT, work_dir=tmp_path / "work") == Mixed(voice, "wav", None, False, "bad_music")
    assert list((tmp_path / "work").iterdir()) == []


@needs_tool
@pytest.mark.parametrize("fmt", ["flac", "webm"])
async def test_a_music_with_no_length_in_its_header_is_refused_until_it_is_written_to_a_file(tmp_path, fmt):
    bed, how = tmp_path / f"bed.{fmt}", {"intro_s": 1, "outro_s": 1, "levels": LEVELS, "timeout_s": WAIT}
    bed.write_bytes(subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", fmt, "-"], input=tone(1, 300),
                                   capture_output=True, check=True).stdout)
    assert (await mix_music(tone(1, 300), "wav", bed, **how)).reason == "bad_music"
    bed.write_bytes(encoded(tone(1, 300), fmt))
    assert (await mix_music(tone(1, 300), "wav", bed, **how)).mixed is True


@needs_tool
@pytest.mark.parametrize("fmt", CONTAINERS)
async def test_a_good_join_is_not_refused_in_any_container(fmt):
    """The second clip opens in silence: with no header to read, the tool takes it for several times longer."""
    sound, silence = tone(1, 300), tone(3, 300, loud=0)
    late = await join_clips([silence, sound], "wav", gap_s=0, sample_rate=RATE, timeout_s=WAIT)
    joined = await join_clips([encoded(sound, fmt), encoded(late, fmt)], fmt, gap_s=0.5, sample_rate=RATE,
                              timeout_s=WAIT)
    assert len(samples_of(joined)) / RATE == pytest.approx(5.5, abs=0.4)       # with the padding of three encodings


@needs_tool
@pytest.mark.parametrize("fmt", CONTAINERS)
async def test_the_seconds_of_a_mix_match_the_clip_in_any_container(tmp_path, fmt):
    bed = tmp_path / "bed.wav"
    bed.write_bytes(tone(1, 300))
    out = await mix_music(encoded(tone(1, 300), fmt), fmt, bed, intro_s=1, outro_s=1, levels=LEVELS, timeout_s=WAIT)
    assert out.mixed is True and out.seconds == pytest.approx(len(samples_of(out.audio)) / RATE, abs=0.1)


@needs_tool
async def test_a_chain_changes_the_voice_and_a_broken_one_does_not_cost_it(tmp_path):
    voice = tone(1, 300)
    out = await apply_voice_filter(voice, "wav", "volume=0.5", timeout_s=WAIT, work_dir=tmp_path)
    assert out.applied is True
    assert loudness(samples_of(out.audio), 0.1, 0.85) == pytest.approx(0.25 / math.sqrt(2), rel=0.02)
    assert await apply_voice_filter(voice, "wav", "volume=loud", timeout_s=WAIT) == (voice, False, "failed")


@needs_tool
@pytest.mark.parametrize("fmt", CONTAINERS)
async def test_a_chain_that_eats_the_whole_voice_gives_the_voice_back(tmp_path, fmt):
    """Silence removal over a quiet voice. The tool writes a header and, for some encoders, still exits 0."""
    quiet = tmp_path / f"quiet.{fmt}"
    subprocess.run(["ffmpeg", "-v", "error", "-i", "-", str(quiet)], input=tone(1, 300, loud=0.001), check=True)
    voice = quiet.read_bytes()
    out = await apply_voice_filter(voice, fmt, "silenceremove=start_periods=1:start_threshold=-30dB",
                                   timeout_s=WAIT, work_dir=tmp_path / "work")
    assert (out.audio, out.applied) == (voice, False) and out.reason in ("empty", "failed")
    kept = await apply_voice_filter(voice, fmt, "volume=0.5", timeout_s=WAIT)       # quiet is not empty
    assert kept.applied is True and kept.reason == ""


@needs_tool
@pytest.mark.parametrize("playlist", [
    "ffconcat version 1.0\nfile other.wav\n",
    "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{folder}/other.wav\n#EXT-X-ENDLIST\n"],
    ids=["list-of-files", "stream-playlist"])
async def test_a_playlist_with_an_audio_name_opens_nothing(tmp_path, playlist):
    (tmp_path / "other.wav").write_bytes(tone(1, 300))
    bed, text = tmp_path / "bed.wav", playlist.format(folder=tmp_path).encode()
    bed.write_bytes(text)
    read = subprocess.run(["ffmpeg", "-v", "error", "-i", str(bed), "-f", "null", "-"], stdin=subprocess.DEVNULL,
                          capture_output=True)
    if read.returncode != 0:
        pytest.skip("this version of the tool refuses the playlist by itself")
    assert await probe_seconds(bed, timeout_s=WAIT) is None
    out = await mix_music(tone(1, 300), "wav", bed, intro_s=1, outro_s=1, levels=LEVELS, timeout_s=WAIT)
    assert (out.mixed, out.reason) == (False, "bad_music")
    assert (await mix_music(text, "wav", tmp_path / "other.wav", intro_s=1, outro_s=1, levels=LEVELS,
                            timeout_s=WAIT)).reason == "unreadable"
    assert (await apply_voice_filter(text, "wav", "volume=1", timeout_s=WAIT)).reason == "failed"
    assert await probe_seconds(tmp_path / "other.wav", timeout_s=WAIT) == pytest.approx(1.0)

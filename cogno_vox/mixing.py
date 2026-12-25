"""
cogno_vox.mixing — a voice clip over a music bed, clips joined in order, a filter over a voice.

Bytes in, bytes out, through ``ffmpeg``/``ffprobe`` (a *soft* dependency, looked up on ``PATH`` at each
call). The caller owns every number: how loud the music plays, how long it opens and closes, the pause
between two clips, the filter chain. Nothing here has a taste of its own.

Two contracts, because the two failures are not alike:

* :func:`mix_music` and :func:`apply_voice_filter` DEGRADE — the voice comes back unchanged and the
  result says so (``mixed=False`` / ``applied=False``) with a ``reason`` from :data:`MIX_REASONS`. Music
  and colour are extras; they never cost the voice.
* :func:`join_clips` RAISES :class:`JoinError`, with the same reasons. A join has no honest fallback: some
  of the clips are not the clip.

What every call guarantees:

1. **a deadline** — ``timeout_s`` is required and covers the whole call. The work runs in a thread, so the
   event loop stays free. When the deadline passes, or the call is cancelled, the tool is killed with
   everything it started;
2. **a clip and not a header** — neither the exit code nor a header is believed: the audio in the file the
   tool wrote is measured, and one with nothing to hear in it (shorter than :data:`MIN_OUTPUT_S`) is a
   failure. A mix measures the voice and the music before it uses them; a join measures each clip, and the
   result against all of them;
3. **ceilings** — bytes in, bytes out (the tool stops writing at the ceiling) and seconds of audio;
4. **files** — written only inside a private temporary folder, removed at the end; ``work_dir`` says where
   that folder is made (the system's temporary folder when ``None``). A path from the caller must be a
   regular file, and reaches the tool as an absolute path — never as a URL;
5. **audio containers only** — a playlist renamed ``.wav`` is refused, so a clip cannot make the tool open
   other files; a filter chain holds only the names in :data:`VOICE_FILTERS`;
6. **no shell** — the arguments are a list, the tool reads no terminal and inherits no secret from the
   environment;
7. **nothing of the caller's in a log or an error** — a reason, and the exit code or the exception's class.
   The tool's own output is discarded: it carries paths.

A wrong *configuration* (levels, ceilings, a deadline that is not a positive number) raises ``ValueError``
before anything runs.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, fields
from typing import Callable, NamedTuple, Optional, Sequence, TypeVar, Union

from cogno_vox.ports import VoxError

log = logging.getLogger(__name__)

PathArg = Union[str, "os.PathLike[str]"]
_T = TypeVar("_T")

REASON_NO_MUSIC = "no_music"        # nothing was asked: no music path, or no opening and no closing
REASON_NO_FILTER = "no_filter"      # nothing was asked: an empty filter chain
REASON_NO_TOOL = "no_tool"          # ffmpeg or ffprobe is not on PATH
REASON_NO_AUDIO = "no_audio"        # an empty clip, no clip at all, or a clip that is not bytes
REASON_BAD_FORMAT = "bad_format"    # a container outside MIX_FORMATS
REASON_BAD_MUSIC = "bad_music"      # the music is not a regular file, or has no audio or no length in its header
REASON_BAD_LENGTH = "bad_length"    # an opening or closing that is not a finite number
REASON_BAD_FILTER = "bad_filter"    # a filter chain outside VOICE_FILTERS, or with quoting in it
REASON_OVER_LIMIT = "over_limit"    # bytes, seconds or clips over a ceiling
REASON_UNREADABLE = "unreadable"    # the voice, or a clip to join, has no audio or no length in its header
REASON_TIMEOUT = "timeout"          # the deadline ended the work (the tool was killed)
REASON_EMPTY = "empty"              # the tool said it went well and left nothing to hear, or lost part of a join
REASON_FAILED = "failed"            # the tool refused the input or had nothing to write, or the disk failed
MIX_REASONS: "frozenset[str]" = frozenset({
    REASON_NO_MUSIC, REASON_NO_FILTER, REASON_NO_TOOL, REASON_NO_AUDIO, REASON_BAD_FORMAT, REASON_BAD_MUSIC,
    REASON_BAD_LENGTH, REASON_BAD_FILTER, REASON_OVER_LIMIT, REASON_UNREADABLE, REASON_TIMEOUT, REASON_EMPTY,
    REASON_FAILED})

#: The containers a clip may come in and go out as. The name is also the file's extension, which is how
#: the tool chooses the encoder.
MIX_FORMATS: "frozenset[str]" = frozenset({"opus", "ogg", "mp3", "wav", "flac", "m4a", "aac", "webm"})

#: The filters a voice chain may name: they change the samples and nothing else. A filter that opens a
#: file, loads a plugin, takes commands or pads without end is not here.
VOICE_FILTERS: "frozenset[str]" = frozenset({
    "acompressor", "acontrast", "acrusher", "adeclick", "adeclip", "aecho", "afade", "afftdn", "agate",
    "alimiter", "allpass", "anlmdn", "aphaser", "aresample", "asetrate", "asoftclip", "atempo", "atrim",
    "bandpass", "bandreject", "bass", "biquad", "chorus", "deesser", "dynaudnorm", "equalizer", "flanger",
    "highpass", "highshelf", "loudnorm", "lowpass", "lowshelf", "silenceremove", "speechnorm", "treble",
    "tremolo", "vibrato", "volume"})

#: The default ceilings of a call: a clip's bytes (each way) and its seconds.
MAX_BYTES = 64 * 1024 * 1024
MAX_SECONDS = 3600.0
#: The longest opening. The tool holds the delayed voice in memory for all of it.
MAX_INTRO_S = 600.0
#: The most clips one join takes: each is an open file in the tool.
MAX_CLIPS = 64
#: The longest deadline a caller may ask for.
MAX_TIMEOUT_S = 3600.0
#: The highest volume a level may set, as a multiplier.
MAX_GAIN = 10.0
#: The shortest pause that is a pause: under it the clips are simply put together.
MIN_GAP_S = 0.001
#: The shortest clip the tool may give back. Under it a container can hold nothing but its encoder's padding.
MIN_OUTPUT_S = 0.25
#: The least of a join that must come out, as a share of its clips and pauses: under it a clip was lost.
MIN_JOIN_SHARE = 0.9

_MAX_CHAIN_CHARS = 2000
_MAX_SAMPLE_RATE = 192_000
# How often a running tool is looked at, to see whether the caller gave up.
_TICK_S = 0.1
# One link of a chain: a name and plain values. No quote, escape, bracket, slash or semicolon, so a comma
# always separates two links and a value never names a path.
_LINK = re.compile(r"([a-z][a-z0-9]*)(?:=[A-Za-z0-9_.:=+|-]*)?")
# The readers the tool may use — audio containers. A playlist reader would open the files it lists.
_DEMUXERS = "aac,aiff,amr,caf,flac,matroska,mov,mp3,ogg,w64,wav"
# What the tool may inherit: where programs and shared libraries are.
_TOOL_ENV = ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "SYSTEMROOT")

_MIME_BY_FORMAT = {"opus": "audio/ogg", "ogg": "audio/ogg", "mp3": "audio/mpeg", "wav": "audio/wav"}


class JoinError(VoxError):
    """Clips that could not be joined. ``reason`` is one of :data:`MIX_REASONS`; ``index`` says which clip
    could not be read, counting from 0, and is ``None`` when the reason is not about one clip. The message
    carries no path and no byte of a clip."""

    def __init__(self, reason: str, index: Optional[int] = None) -> None:
        self.reason, self.index = reason if reason in MIX_REASONS else REASON_FAILED, index
        super().__init__(self.reason if index is None else f"{self.reason} clip:{index}")


@dataclass(frozen=True)
class MixLevels:
    """How the music sits around the voice. Every field is required; volumes are multipliers.

    * ``full`` — the music's volume while nobody speaks;
    * ``bed`` — its volume under the voice, never above ``full``;
    * ``voice_gain`` — the voice's own volume, above zero;
    * ``fade_in_s`` — from silence, at the start of the clip;
    * ``duck_s`` — the slide from ``full`` to ``bed`` that ends as the voice enters;
    * ``rise_s`` — the way back from ``bed`` to ``full``, which starts as the voice ends;
    * ``fade_out_s`` — to silence, at the end of the clip.
    """

    full: float
    bed: float
    voice_gain: float
    fade_in_s: float
    duck_s: float
    rise_s: float
    fade_out_s: float

    def __post_init__(self) -> None:
        for field in fields(self):
            ceiling = MAX_INTRO_S if field.name.endswith("_s") else MAX_GAIN
            _setting(field.name, getattr(self, field.name), ceiling)
        if self.voice_gain <= 0:
            raise ValueError("voice_gain must be above zero")
        if self.bed > self.full:
            raise ValueError("bed must not be above full")


class Mixed(NamedTuple):
    """What :func:`mix_music` returns: the clip, its format as the caller named it, its length in seconds and
    whether the music is in it. ``reason`` is empty when it is. ``seconds`` is measured on the clip after the
    mix, never worked out from what was asked; it is ``None`` when nothing was mixed — never 0."""

    audio: bytes
    fmt: str
    seconds: Optional[float]
    mixed: bool
    reason: str = ""

    def __repr__(self) -> str:
        return (f"Mixed(audio=<{len(self.audio or b'')} bytes>, fmt={self.fmt!r}, seconds={self.seconds!r}, "
                f"mixed={self.mixed!r}, reason={self.reason!r})")


class Filtered(NamedTuple):
    """What :func:`apply_voice_filter` returns: the voice and whether the chain ran over it. ``reason`` is
    empty when it did."""

    audio: bytes
    applied: bool
    reason: str = ""

    def __repr__(self) -> str:
        return f"Filtered(audio=<{len(self.audio or b'')} bytes>, applied={self.applied!r}, reason={self.reason!r})"


# ── numbers and names ─────────────────────────────────────────────────────────────────────────────────
def _finite(value: object) -> Optional[float]:
    """``value`` as a finite float; ``None`` for a bool, a non-number, NaN, infinity or an integer too
    large to be one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _setting(name: str, value: object, ceiling: float) -> float:
    """A configured number between zero and ``ceiling``, or ``ValueError`` naming the setting."""
    number = _finite(value)
    if number is None or not 0 <= number <= ceiling:
        raise ValueError(f"{name} must be a number from 0 to {ceiling:g}")
    return number


def _deadline(timeout_s: object) -> float:
    seconds = _setting("timeout_s", timeout_s, MAX_TIMEOUT_S)
    if seconds <= 0:
        raise ValueError("timeout_s must be above zero")
    return time.monotonic() + seconds


def _ceiling(max_bytes: object) -> int:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    return max_bytes


def _n(value: float) -> str:
    """A number as a filter expression takes it: ``4`` for ``4.0``."""
    return f"{float(value):g}"


def _extension(fmt: object) -> Optional[str]:
    ext = fmt.lstrip(".").lower() if isinstance(fmt, str) else ""
    return ext if ext in MIX_FORMATS else None


def mime_for_format(fmt: str) -> str:
    """The ``Content-Type`` of a clip in this container. Opus travels in an Ogg container, so it is
    ``audio/ogg``; a container not listed is ``application/octet-stream`` rather than a guess."""
    name = fmt.lstrip(".").lower() if isinstance(fmt, str) else ""
    return _MIME_BY_FORMAT.get(name, "application/octet-stream")


# ── the mix, as text ──────────────────────────────────────────────────────────────────────────────────
def duck_filter(intro_s: float, outro_s: float, voice_s: float, *, levels: MixLevels) -> str:
    """The ``filter_complex`` of :func:`mix_music`: input ``0`` is the voice, ``1`` the music, ``[out]``
    the mix. PURE — it runs nothing.

    The music is ONE continuous track under the voice. The voice enters at ``intro_s`` and ends
    ``voice_s`` later; the clip ends ``outro_s`` after that. A negative length counts as zero.

    * the music is cut to the whole length and its volume follows a curve: ``full``, down to ``bed`` over
      the last ``duck_s`` of the opening, ``bed`` under the whole voice, back to ``full`` over ``rise_s``;
    * it fades in over ``fade_in_s`` and out over ``fade_out_s``. No slide or fade is longer than the stretch
      it is in;
    * the voice is delayed by the opening and set to ``voice_gain``;
    * the two are summed with no normalisation, so each level stays as it was set.

    Raises ``ValueError`` for a length that is not a finite number."""
    lengths = [_finite(value) for value in (intro_s, outro_s, voice_s)]
    if None in lengths:
        raise ValueError("a length must be a finite number")
    opening, closing, voice = (max(0.0, value or 0.0) for value in lengths)
    leave = opening + voice
    total = leave + closing
    if not math.isfinite(total * 1000):
        raise ValueError("a length is too large")
    drop = levels.full - levels.bed
    down = min(levels.duck_s, opening)
    rise = min(levels.rise_s, closing)
    hold = opening - down
    # The volume curve, stretch by stretch: one with no width drops out instead of dividing by zero.
    curve: "list[tuple[float, str]]" = []
    if hold > 0:
        curve.append((hold, _n(levels.full)))
    if down > 0:
        curve.append((opening, f"{_n(levels.full)}-{_n(drop)}*(t-{_n(hold)})/{_n(down)}"))
    curve.append((leave, _n(levels.bed)))
    if rise > 0:
        curve.append((leave + rise, f"{_n(levels.bed)}+{_n(drop)}*(t-{_n(leave)})/{_n(rise)}"))
    volume = _n(levels.full)
    for until, value in reversed(curve):
        volume = f"if(lt(t,{_n(until)}),{value},{volume})"
    music = [f"[1:a]atrim=0:{_n(total)}", f"volume='{volume}':eval=frame"]
    fade_in = min(levels.fade_in_s, opening if opening > 0 else total)
    if fade_in > 0:
        music.append(f"afade=t=in:st=0:d={_n(fade_in)}")
    fade_out = min(levels.fade_out_s, closing)
    if fade_out > 0:
        music.append(f"afade=t=out:st={_n(total - fade_out)}:d={_n(fade_out)}")
    return (",".join(music) + "[music];"
            f"[0:a]adelay={_n(opening * 1000)}:all=1,volume={_n(levels.voice_gain)}[voice];"
            "[voice][music]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[out]")


def _join_filter(count: int, gap_s: float, sample_rate: int) -> str:
    # `apad=pad_dur=0` pads for ever, so no pause is no filter.
    pause = f",apad=pad_dur={_n(gap_s)}" if gap_s >= MIN_GAP_S else ""
    links = [f"[{i}:a]aformat=sample_rates={sample_rate}:channel_layouts=mono"
             f"{pause if i < count - 1 else ''}[a{i}]" for i in range(count)]
    order = "".join(f"[a{i}]" for i in range(count))
    return ";".join(links) + f";{order}concat=n={count}:v=0:a=1[out]"


def voice_filter_allowed(chain: object) -> bool:
    """Whether :func:`apply_voice_filter` would run this chain: links separated by commas, each a name in
    :data:`VOICE_FILTERS` with plain values. For checking a configured chain where it is written."""
    if not isinstance(chain, str) or len(chain) > _MAX_CHAIN_CHARS:
        return False
    links = [_LINK.fullmatch(link) for link in chain.split(",")]
    return all(link is not None and link[1] in VOICE_FILTERS for link in links)


# ── the tool ──────────────────────────────────────────────────────────────────────────────────────────
class _Stop(Exception):
    """The work ended early. It says nothing itself: the :class:`_Job` it ended says why."""


class _Unhappy(_Stop):
    """The tool ran to its end and gave an exit code that is not zero."""


class _Length(NamedTuple):
    told: float     # the seconds the file's header gives
    held: float     # the seconds of audio that are in the file


class _Job:
    """The work of one call: until when, whether anybody still waits for it, and why it ended early."""

    def __init__(self, timeout_s: object) -> None:
        self.until = _deadline(timeout_s)
        self.dropped = threading.Event()        # set by the event loop when the call is over
        self.reason, self.detail = "", "-"
        self.clip: Optional[int] = None         # which clip of a join the reason is about

    def left(self) -> float:
        """The seconds this work still has: none once the deadline passed or the caller gave up."""
        return 0.0 if self.dropped.is_set() else max(0.0, self.until - time.monotonic())

    def stop(self, reason: str, detail: str = "-") -> _Stop:
        """Note why the work ends here: one of :data:`MIX_REASONS`, and an exit code or an exception's
        class — never its text."""
        self.reason, self.detail = reason, detail
        return _Stop()


async def _off_loop(job: _Job, work: "Callable[[], _T]") -> _T:
    """Run ``work`` in a thread. Whichever way the wait ends, the job is dropped: after a cancellation the
    thread is still there, and this is how it learns to kill the tool and leave."""
    try:
        return await asyncio.to_thread(work)
    finally:
        job.dropped.set()


def _kill(tool: "subprocess.Popen[str]") -> None:
    """Kill the tool and whatever it started. ``ffmpeg`` on ``PATH`` may be a wrapper, and killing that
    alone would leave the real one running."""
    if sys.platform != "win32":
        try:
            os.killpg(tool.pid, signal.SIGKILL)     # it leads a group of its own: see `_execute`
        except OSError:
            pass                                    # the group is already gone
    tool.kill()


def _execute(argv: Sequence[str], *, cwd: str, env: "dict[str, str]", job: _Job) -> "tuple[Optional[int], str]":
    """Run a program for as long as ``job`` lasts: its exit code and what it printed, or ``None`` for the
    code when it was killed because the time was over. Its error output is discarded unread, so a broken
    file that makes it complain without end fills nothing."""
    with subprocess.Popen(argv, cwd=cwd, env=env, text=True, start_new_session=True, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as tool:
        try:
            while (left := job.left()) > 0:
                try:
                    printed, _ = tool.communicate(timeout=min(left, _TICK_S))
                except subprocess.TimeoutExpired:
                    continue
                return tool.returncode, printed
        finally:
            if tool.returncode is None:
                _kill(tool)
    return None, ""


def _tool(job: _Job, name: str) -> str:
    """The absolute path of an external tool (the working folder changes under it)."""
    found = shutil.which(name)
    if found is None:
        raise job.stop(REASON_NO_TOOL)
    return os.path.abspath(found)


def _run(job: _Job, name: str, args: Sequence[str], *, cwd: str) -> str:
    """Run a tool and return what it printed; :class:`_Stop` when it is absent, late or unhappy."""
    argv = [_tool(job, name), *args]
    env = {key: os.environ[key] for key in _TOOL_ENV if key in os.environ}
    code, printed = _execute(argv, cwd=cwd, env=env, job=job) if job.left() > 0 else (None, "")
    if code is None:
        raise job.stop(REASON_FAILED, "cancelled") if job.dropped.is_set() else job.stop(REASON_TIMEOUT)
    if code != 0:
        job.stop(REASON_FAILED, f"exit:{code}")
        raise _Unhappy
    return printed


def _render(job: _Job, inputs: Sequence[str], output: str, *, max_bytes: int,
            least: float = MIN_OUTPUT_S) -> "tuple[bytes, float]":
    """Run ``ffmpeg`` with ``inputs`` (files and filters) into ``output`` and read the file back, with the
    seconds of audio measured in it. Under ``least`` of them it is a failure.

    A filter can eat the whole clip, and the tool then writes a header and calls it a success. It is asked
    to fail instead, but not every encoder lets it notice, so the file is measured too."""
    folder = os.path.dirname(output)
    _run(job, "ffmpeg", ["-nostdin", "-v", "quiet", "-y", "-abort_on", "empty_output", *inputs, "-vn",
                         "-fs", str(max_bytes), output], cwd=folder)
    size = os.path.getsize(output)
    if size >= max_bytes:                           # the tool stops there: the clip is cut
        raise job.stop(REASON_OVER_LIMIT)
    length = _length(job, output, cwd=folder) if size else None
    if length is None or length.held < least:
        raise job.stop(REASON_EMPTY)
    with open(output, "rb") as handle:
        return handle.read(), length.held


def _source(path: str) -> "list[str]":
    return ["-format_whitelist", _DEMUXERS, "-i", path]


def _measure(job: _Job, path: str, *, cwd: str) -> Optional[float]:
    printed = _run(job, "ffprobe", ["-v", "quiet", "-format_whitelist", _DEMUXERS, "-show_entries",
                                    "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
                   cwd=cwd)
    try:
        seconds = _finite(float(printed.strip()))
    except ValueError:
        return None
    return seconds if seconds is not None and seconds >= 0 else None


def _length(job: _Job, path: str, *, cwd: str) -> Optional[_Length]:
    """What a file holds, packet by packet; ``None`` for no audio at all or no length in the header.

    A header is not enough. It can promise audio that is not there, and in a container without one (raw
    AAC, some MP3) the tool guesses the length from the first bytes, several times too long or too short."""
    printed = _run(job, "ffprobe", ["-v", "quiet", "-format_whitelist", _DEMUXERS, "-select_streams", "a:0",
                                    "-show_entries", "packet=duration:stream=time_base:format=duration",
                                    "-of", "csv", path], cwd=cwd)
    # A packet with no length of its own says N/A and is not counted.
    ticks = sum(int(count) for count in re.findall(r"^packet,(\d+)", printed, re.M))
    unit = re.search(r"^stream,(\d+)/([1-9]\d*)", printed, re.M)
    header = re.search(r"^format,(\d+(?:\.\d+)?)$", printed, re.M)
    if unit is None or header is None:
        return None
    length = _Length(float(header[1]), ticks * int(unit[1]) / int(unit[2]))
    return length if length.told > 0 and length.held > 0 else None


def _input_length(job: _Job, path: str, *, cwd: str) -> Optional[_Length]:
    """The same for a file that goes in: one the tool cannot read has no length either."""
    try:
        return _length(job, path, cwd=cwd)
    except _Unhappy:
        return None


def _regular_file(path: PathArg) -> Optional[str]:
    """The absolute path of an existing regular file, or ``None``."""
    try:
        full = os.path.abspath(os.fsdecode(path))
        return full if os.path.isfile(full) else None
    except (TypeError, ValueError, OSError):
        return None


def _workspace(job: _Job, work_dir: Optional[PathArg]) -> "tempfile.TemporaryDirectory[str]":
    """A private temporary folder: inside ``work_dir``, made when missing, or the system's for ``None``.
    An empty ``work_dir`` is a mistake and fails; it never means the system's. Without the two tools nothing
    is written."""
    for name in ("ffmpeg", "ffprobe"):
        _tool(job, name)
    parent = None
    if work_dir is not None:
        os.makedirs(work_dir, exist_ok=True)
        parent = os.path.abspath(work_dir)
    return tempfile.TemporaryDirectory(dir=parent, prefix="cogno-vox-mix-")


def _write(folder: str, name: str, audio: "Union[bytes, bytearray]") -> str:
    path = os.path.join(folder, name)
    with open(path, "wb") as handle:
        handle.write(audio)
    return path


def _clip(job: _Job, audio: object, max_bytes: int) -> "Union[bytes, bytearray]":
    if not isinstance(audio, (bytes, bytearray)) or not audio:
        raise job.stop(REASON_NO_AUDIO)
    if len(audio) > max_bytes:
        raise job.stop(REASON_OVER_LIMIT)
    return audio


def _container(job: _Job, fmt: object) -> str:
    ext = _extension(fmt)
    if ext is None:
        raise job.stop(REASON_BAD_FORMAT)
    return ext


# ── what a caller uses ────────────────────────────────────────────────────────────────────────────────
async def probe_seconds(path: PathArg, *, timeout_s: float) -> Optional[float]:
    """The length of an audio file in seconds, or ``None`` when it cannot be read (no ``ffprobe``, not an
    audio file, too slow). Never raises for the file; never guesses."""
    job = _Job(timeout_s)

    def work() -> Optional[float]:
        full = _regular_file(path)
        if full is None:
            return None
        try:
            return _measure(job, full, cwd=os.path.dirname(full))
        except Exception:  # noqa: BLE001 — an unreadable length is `None`, never a guess
            return None

    return await _off_loop(job, work)


async def mix_music(voice: bytes, fmt: str, music_path: Optional[PathArg], *, intro_s: float, outro_s: float,
                    levels: MixLevels, timeout_s: float, work_dir: Optional[PathArg] = None,
                    max_bytes: int = MAX_BYTES, max_seconds: float = MAX_SECONDS) -> Mixed:
    """Lay one continuous music track under a voice clip (:func:`duck_filter`): it opens for ``intro_s``,
    ducks under the voice and closes for ``outro_s``. A music file shorter than that repeats.

    The clip comes back in the format it came in and lasts opening + voice + closing; ``seconds`` is what was
    measured in it, so an encoder's padding shows. Anything that goes wrong gives the voice back unchanged,
    ``mixed=False`` and the ``reason``; with no music path, or neither an opening nor a closing, that is simply
    the answer and nothing is logged.

    The voice and the music are measured first. One with no audio in it, or no length in its header (a FLAC or
    WebM written to a pipe: write it to a file), is refused: ``unreadable`` for the voice, ``bad_music`` for
    the music."""
    job, limit = _Job(timeout_s), _ceiling(max_bytes)
    longest = _setting("max_seconds", max_seconds, float("inf"))

    def work() -> Mixed:
        opening, closing = _finite(intro_s), _finite(outro_s)
        if not music_path or (opening is not None and closing is not None and max(opening, closing) <= 0):
            return Mixed(voice, fmt, None, False, REASON_NO_MUSIC)
        try:
            if opening is None or closing is None:
                raise job.stop(REASON_BAD_LENGTH)
            opening, closing = max(0.0, opening), max(0.0, closing)
            audio, ext = _clip(job, voice, limit), _container(job, fmt)
            if opening > MAX_INTRO_S or opening + closing > longest:
                raise job.stop(REASON_OVER_LIMIT)
            music = _regular_file(music_path)
            if music is None:
                raise job.stop(REASON_BAD_MUSIC)
            with _workspace(job, work_dir) as folder:
                source = _write(folder, f"voice.{ext}", audio)
                spoken = _input_length(job, source, cwd=folder)
                if spoken is None:                   # no length, no safe curve
                    raise job.stop(REASON_UNREADABLE)
                total = opening + spoken.told + closing
                if total > longest:
                    raise job.stop(REASON_OVER_LIMIT)
                if _input_length(job, music, cwd=folder) is None:       # the tool would call silence a success
                    raise job.stop(REASON_BAD_MUSIC)
                graph = duck_filter(opening, closing, spoken.told, levels=levels)
                clip, seconds = _render(job, [*_source(source), "-stream_loop", "-1", *_source(music),
                                              "-filter_complex", graph, "-map", "[out]"],
                                        os.path.join(folder, f"mix.{ext}"), max_bytes=limit)
            return Mixed(clip, fmt, seconds, True)
        except _Stop:
            pass                                     # `job` says why
        except Exception as exc:  # noqa: BLE001 — the music never costs the voice
            job.stop(REASON_FAILED, type(exc).__name__)
        log.warning("stage=MIX event=mix_degraded reason=%s detail=%s", job.reason, job.detail)
        return Mixed(voice, fmt, None, False, job.reason)

    return await _off_loop(job, work)


async def apply_voice_filter(voice: bytes, fmt: str, chain: str, *, timeout_s: float,
                             work_dir: Optional[PathArg] = None, max_bytes: int = MAX_BYTES) -> Filtered:
    """Run an ``ffmpeg`` audio filter chain over a voice clip, in the format it came in. An empty chain is
    «as it is». Anything that goes wrong, a chain :func:`voice_filter_allowed` refuses or one that leaves
    nothing to hear among it, gives the voice back unchanged, ``applied=False`` and the ``reason``."""
    job, limit = _Job(timeout_s), _ceiling(max_bytes)

    def work() -> Filtered:
        if not chain:
            return Filtered(voice, False, REASON_NO_FILTER)
        try:
            if not voice_filter_allowed(chain):
                raise job.stop(REASON_BAD_FILTER)
            audio, ext = _clip(job, voice, limit), _container(job, fmt)
            with _workspace(job, work_dir) as folder:
                source = _write(folder, f"voice.{ext}", audio)
                treated, _ = _render(job, [*_source(source), "-af", chain],
                                     os.path.join(folder, f"filtered.{ext}"), max_bytes=limit)
                return Filtered(treated, True)
        except _Stop:
            pass                                     # `job` says why
        except Exception as exc:  # noqa: BLE001 — a filter never costs the voice
            job.stop(REASON_FAILED, type(exc).__name__)
        log.warning("stage=MIX event=voice_filter_degraded reason=%s detail=%s", job.reason, job.detail)
        return Filtered(voice, False, job.reason)

    return await _off_loop(job, work)


async def join_clips(clips: Sequence[bytes], fmt: str, *, gap_s: float, sample_rate: int, timeout_s: float,
                     work_dir: Optional[PathArg] = None, max_bytes: int = MAX_BYTES) -> bytes:
    """Join clips of one format, in order, into one mono clip at ``sample_rate``, with ``gap_s`` of silence
    between two of them (under :data:`MIN_GAP_S`, none). Raises :class:`JoinError` for anything else than
    the whole clip; ``max_bytes`` counts the clips together.

    Each clip is measured first: one with no audio in it, or no length in its header (a FLAC or WebM written
    to a pipe), is refused as ``unreadable`` with its ``index``."""
    job, limit = _Job(timeout_s), _ceiling(max_bytes)
    gap = _setting("gap_s", gap_s, MAX_INTRO_S)
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) \
            or not 0 < sample_rate <= _MAX_SAMPLE_RATE:
        raise ValueError(f"sample_rate must be an integer from 1 to {_MAX_SAMPLE_RATE}")

    def work() -> bytes:
        try:
            if not clips:
                raise job.stop(REASON_NO_AUDIO)
            if len(clips) > MAX_CLIPS:
                raise job.stop(REASON_OVER_LIMIT)
            ext, room = _container(job, fmt), limit
            for clip in clips:
                room -= len(_clip(job, clip, room))
            with _workspace(job, work_dir) as folder:
                inputs: "list[str]" = []
                whole = gap * (len(clips) - 1) if gap >= MIN_GAP_S else 0.0
                for i, clip in enumerate(clips):
                    path = _write(folder, f"clip{i}.{ext}", clip)
                    length = _input_length(job, path, cwd=folder)
                    if length is None:                # the tool would drop the clips after it and say nothing
                        job.clip = i
                        raise job.stop(REASON_UNREADABLE, f"clip:{i}")
                    whole += length.held
                    inputs += _source(path)
                return _render(job, [*inputs, "-filter_complex", _join_filter(len(clips), gap, sample_rate),
                                     "-map", "[out]"],
                               os.path.join(folder, f"joined.{ext}"), max_bytes=limit,
                               least=max(MIN_OUTPUT_S, MIN_JOIN_SHARE * whole))[0]
        except _Stop:
            pass                                     # `job` says why
        except Exception as exc:  # noqa: BLE001 — raised below, outside, so it carries no context
            job.stop(REASON_FAILED, type(exc).__name__)
        log.warning("stage=MIX event=clip_join_failed reason=%s detail=%s", job.reason, job.detail)
        return b""

    joined = await _off_loop(job, work)
    if job.reason:
        raise JoinError(job.reason, job.clip)
    return joined

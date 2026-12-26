"""
cogno_vox.media.speech_text — a written reply made ready for the ear.

A reply that is going to be spoken still carries what a voice cannot: markdown, emojis, a list, a street
address, a link, and figures written the way the eye reads them (``R$ 60,00``, ``15h``, ``26/11``).
:func:`speech_split` turns it into two halves:

* ``spoken`` — the prose, with the marks taken out and, in Portuguese, the figures said the way people say
  them. When there is a ``written`` half it ends with the host's sentence that says so;
* ``written`` — what a voice cannot carry, in the order it stood: list items, address lines, links, and the
  codes the host names. It is a message of its own, sent after the audio, and ``""`` for an ordinary reply.

A link or a code in the MIDDLE of a sentence is lifted by itself and the sentence stays in the voice. A short
list (``max_spoken_items``) is spoken where it stands: it is often the only place a fact is, and it is easy to
hear. A longer one goes in writing whole, and none of its items is spoken. No line is ever dropped.

It is a pure function: the reply that was written is not changed, and a host that fails to synthesize ``spoken``
sends that one. The figures are Portuguese and the address cues Brazilian (language data); in any other language
the figures stay as they are written.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, Collection, Optional

# ── what a voice cannot carry ────────────────────────────────────────────────────────────────

# A list item: "-", "•", "*", "–", "1." or "1)" at the start of a line.
_LIST_LINE = re.compile(r"^\s*(?:[-*•–]|\d+[.)])\s+\S")
_LIST_MARK = re.compile(r"^\s*(?:[-*•–]|\d+[.)])\s+")
# A link: a scheme, a bare "www." host, or a chat short link with neither. It stops BEFORE the mark that ends a
# sentence, so the full stop stays in the voice.
_URL_BODY = r"\b(?:https?://|www\.|wa\.me/)\S*[^\s.,;:!?)\]]"
_URL = re.compile(_URL_BODY, re.IGNORECASE)
# A line with the cues of a Brazilian street address. A line taken for one by mistake is written instead of
# spoken, and nothing of it is lost.
_ADDRESS = re.compile(r"(?i)(?:\bRua\b|\bAv\.?\b|\bAvenida\b|\bAlameda\b|\bTravessa\b|\bRodovia\b|"
                      r"\bCEP\b|\bn[ºo°]\.?\s*\d|\bn[uú]mero\s+\d)")
# The blank a lifted link leaves before a mark. The look-behind starts it at the beginning of a run of blanks
# only: tried at each blank of a long run, it would read the rest of the run every time.
_SPACE_BEFORE_PUNCT = re.compile(r"(?<!\s)\s+([.,;:!?)])")
_BLANKS = re.compile(r"[ \t]{2,}")


@lru_cache(maxsize=32)
def _lifted(code_prefixes: "tuple[str, ...]") -> "re.Pattern[str]":
    """The links and the codes that leave a spoken line. A code is a prefix, a hyphen and letters or digits, in
    any case; the hyphen is what keeps an ordinary word from being one."""
    if not code_prefixes:
        return _URL
    codes = "|".join(re.escape(prefix) for prefix in code_prefixes)
    return re.compile(rf"{_URL_BODY}|\b(?:{codes})-[A-Za-z0-9][A-Za-z0-9-]*", re.IGNORECASE)


def _lift(line: str, pattern: "re.Pattern[str]", sink: "list[str]") -> str:
    """``line`` without its links and codes, which go to ``sink`` in order. A line that was only those comes
    back empty."""
    if not pattern.search(line):
        return line

    def grab(match: "re.Match[str]") -> str:
        sink.append(match.group(0).rstrip("-"))
        return " "

    line = _SPACE_BEFORE_PUNCT.sub(r"\1", pattern.sub(grab, line))
    return _BLANKS.sub(" ", line).strip()


# ── figures, in Portuguese ───────────────────────────────────────────────────────────────────

_UNITS = ("zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze",
          "treze", "catorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove")
_TENS = ("", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa")
_HUNDREDS = ("", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos",
             "oitocentos", "novecentos")
_MONTHS = ("", "janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro",
           "outubro", "novembro", "dezembro")


def _cardinal(n: int) -> str:
    """``n`` in Portuguese words, from 0 to 9999; a larger number as its digits."""
    if n > 9999:
        return str(n)
    if n < 20:
        return _UNITS[n]
    if n < 100:
        tens, rest = divmod(n, 10)
        return _TENS[tens] + (f" e {_UNITS[rest]}" if rest else "")
    if n == 100:
        return "cem"
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return _HUNDREDS[hundreds] + (f" e {_cardinal(rest)}" if rest else "")
    thousands, rest = divmod(n, 1000)
    head = "mil" if thousands == 1 else f"{_cardinal(thousands)} mil"
    if not rest:
        return head
    return f"{head}{' e ' if rest < 100 or rest % 100 == 0 else ' '}{_cardinal(rest)}"


def _feminine(n: int) -> str:
    """``n``, below a hundred, before a feminine noun: only its last word, «um» or «dois», changes."""
    tens, blank, last = _cardinal(n).rpartition(" ")
    return tens + blank + {"um": "uma", "dois": "duas"}.get(last, last)


#: Everything that stands where an amount does, and the amount it may be.
_FIGURE = re.compile(r"R\$\s*(\d(?:[\d.,]*\d)?)")
_AMOUNT = re.compile(r"(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{2}))?")
#: What makes the figure before it a number of thousands or of millions, and not of reais.
_SCALE = re.compile(r"\s*(?:mil|milh(?:ão|ões)|bilh(?:ão|ões)|k|mi|bi)\b", re.IGNORECASE)
#: The first digits of a figure, whatever comes after them.
_LEADING_AMOUNT = re.compile(r"R\$\s*(\d{1,3}(?:\.\d{3})*)(?:,(\d{2}))?")
_TIME = re.compile(r"\b(\d{1,2})h(\d{2})?\b")
# dd/mm, with a year or without, together with a "dia" that is already there, so that it is not said twice.
_DATE = re.compile(r"(?i)(?:\bdia\s+)?\b(\d{1,2})/(\d{1,2})(?:/\d{2,4})?\b")
#: The most digits Python reads as a number without being told to.
_MAX_DIGITS = 4300


def _said(amount: "re.Match[str]", as_written: str) -> str:
    digits = amount.group(1).replace(".", "")
    if len(digits) > _MAX_DIGITS:
        return as_written
    whole, cents = int(digits), int(amount.group(2) or 0)
    said = f"{_cardinal(whole)} {'real' if whole == 1 else 'reais'}"
    if cents:
        said += f" e {_cardinal(cents)} {'centavo' if cents == 1 else 'centavos'}"
    return said


def _say_figure(match: "re.Match[str]") -> str:
    amount = _AMOUNT.fullmatch(match.group(1))
    if not amount or _SCALE.match(match.string, match.end()):
        return match.group(0)
    return _said(amount, match.group(0))


def _say_time(match: "re.Match[str]") -> str:
    hours, minutes = int(match.group(1)), int(match.group(2) or 0)
    said = f"{_feminine(hours)} {'hora' if hours == 1 else 'horas'}"
    if minutes:
        said += f" e {_cardinal(minutes)} {'minuto' if minutes == 1 else 'minutos'}"
    return said


def _say_date(match: "re.Match[str]") -> str:
    day, month = int(match.group(1)), int(match.group(2))
    return f"dia {day} de {_MONTHS[month]}" if 1 <= month <= 12 and 1 <= day <= 31 else match.group(0)


def _say_figures(text: str, partial_amounts: bool) -> str:
    if partial_amounts:
        text = _LEADING_AMOUNT.sub(lambda match: _said(match, match.group(0)), text)
    else:
        text = _FIGURE.sub(_say_figure, text)
    return _DATE.sub(_say_date, _TIME.sub(_say_time, text))


# ── marks ────────────────────────────────────────────────────────────────────────────────────

_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F0FF\U00002190-\U000021FF"
    "\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F\U0001F1E6-\U0001F1FF]")
_EMPHASIS = re.compile(r"\*\*|__|\*|_|`")
_HASHES = re.compile(r"#+")


def _without_links(text: str) -> str:
    """``[words](address)`` → ``words``. A scan and not a pattern: over a text of opening brackets a pattern
    reads to the end again from each of them."""
    out: "list[str]" = []
    done = close = 0
    while (close := text.find("](", close)) != -1:
        # The words start at the first bracket opened since the last one that was closed.
        opened = text.find("[", max(done, text.rfind("]", done, close) + 1), close)
        if opened == -1 or opened + 1 == close:
            close += 1
            continue
        end = text.find(")", close + 2)
        if end == -1:
            break
        if end == close + 2:
            close += 1
            continue
        out += [text[done:opened], text[opened + 1:close]]
        done = close = end + 1
    return "".join(out) + text[done:]


def _without_headings(text: str) -> str:
    """The text without the hashes that open a line, up to six of them, and the blanks around them. A scan for
    the same reason: a run of empty lines would be read again from each of them."""
    out: "list[str]" = []
    done = 0
    for hashes in _HASHES.finditer(text):
        start = hashes.start()
        while start > done and text[start - 1].isspace():
            start -= 1
        if start and text[start - 1] != "\n":
            line = text.find("\n", start, hashes.start())
            if line == -1:
                continue
            start = line + 1
        out.append(text[done:start])
        done = min(hashes.end(), hashes.start() + 6)
        while done < len(text) and text[done].isspace():
            done += 1
    return "".join(out) + text[done:]


def _without_marks(text: str) -> str:
    text = _EMOJI.sub("", _EMPHASIS.sub("", _without_headings(_without_links(text))))
    text = "\n".join(_BLANKS.sub(" ", line).rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ── the split ────────────────────────────────────────────────────────────────────────────────


def speech_split(text: str, *, language: str, closing: str, max_spoken_items: int,
                 code_prefixes: "Collection[str]" = (),
                 lift_paragraph: "Optional[Callable[[str], tuple[str, str]]]" = None,
                 partial_amounts: bool = False) -> "tuple[str, str]":
    """``(spoken, written)`` for a reply that is going to be heard. An empty reply is ``("", "")``.

    Args:
        text: the reply, as it was written.
        language: the reply's. Only a Portuguese one has its figures said in words.
        closing: the host's sentence for "the rest went in writing". It ends ``spoken`` when, and only when,
            ``written`` is not empty.
        max_spoken_items: how many list items a reply may have and still have them spoken where they stand,
            without their marks. They are counted over the whole reply. With one more, all of them are written
            and none is spoken: a list is never cut. An item with a link or an address is always written, and
            is not counted.
        code_prefixes: the codes of the host that no ear can follow, by what they start with: ``("ORDER",)``
            for ``ORDER-7K2F``. They are written wherever they stand.
        lift_paragraph: takes one paragraph the host itself added out of the reply: ``(paragraph, rest)``, or
            ``("", reply)`` when there is none. It is written after everything else.
        partial_amounts: UNSAFE, for a host that has to repeat speech it already approved. An amount is said
            only when the whole figure is one, and one that a word multiplies (``R$ 2 mil``, ``R$ 3 milhões``,
            ``R$ 10k``) is left as it is written; ``True`` says the first digits that could be one and leaves
            what comes after them, so that ``R$ 1500`` is heard as a hundred and fifty, and ``R$ 2 mil`` as two
            reais.
    """
    if isinstance(max_spoken_items, bool) or not isinstance(max_spoken_items, int) or max_spoken_items < 0:
        raise ValueError("max_spoken_items must be a whole number, zero or more")
    if isinstance(code_prefixes, str) or not all(isinstance(p, str) and p.strip() for p in code_prefixes):
        raise ValueError("code_prefixes must be a collection of texts, none of them empty")
    if not text or not text.strip():
        return "", ""
    own = ""
    if lift_paragraph is not None:
        own, text = lift_paragraph(text)

    lifted = _lifted(tuple(code_prefixes))
    lines = text.split("\n")
    items = [bool(_LIST_LINE.match(line)) and not _URL.search(line) and not _ADDRESS.search(line)
             for line in lines]
    speak_items = sum(items) <= max_spoken_items
    said: "list[str]" = []
    written_lines: "list[str]" = []
    for line, item in zip(lines, items):
        if item and speak_items:
            said.append(_lift(_LIST_MARK.sub("", line), lifted, written_lines))
        elif _LIST_LINE.match(line) or _ADDRESS.search(line):
            written_lines.append(line)
        else:
            said.append(_lift(line, lifted, written_lines))
    written = "\n".join(line.strip() for line in [*written_lines, own] if line.strip())

    spoken = "\n".join(said)
    if (language or "").lower().startswith("pt"):
        spoken = _say_figures(spoken, partial_amounts is True)
    spoken = _without_marks(spoken)
    if written:
        # An invitation whose list went to writing («The titles are:») ends as a statement.
        if spoken.endswith(":"):
            spoken = spoken[:-1] + "."
        spoken = f"{spoken}\n\n{closing}".strip() if spoken else closing
    return spoken, written

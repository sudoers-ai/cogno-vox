"""
cogno_vox.media.vision — a picture or a document in, for one company at a time.

What a vision model writes goes into a conversation as if the person had written it, so two things are checked
that no engine says by itself. A model that will not describe a picture answers with a sentence, and that
sentence is not a description (:func:`is_refusal`). And no model says that it cannot read: it makes the missing
part up. So the result carries the ``tier`` that wrote it, a self-hosted model that is not there switches the
gate off (:func:`model_is_served`, :func:`arm`), and a second, smaller model behind it is used only when the host
names one.

No sentence of this module reaches a person or a model. The request to the model is the host's ``prompt``, or
the package's own :data:`~cogno_vox.vision.DEFAULT_VISION_PROMPT`; the label in front of a description is the
host's :class:`OriginLabels`. The description itself is somebody else's text: a picture can hold any words,
including words written for a model.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Iterable, Iterator, Optional, TypeVar

import httpx

from cogno_vox.factory import create_vision_analyzer
from cogno_vox.media.choice import (
    LOCAL_NAMES,
    cloud_tier_url,
    company_of,
    floor,
    ledger,
    offered,
    positive,
    provider_of,
    report,
    split_choice,
    tier_of,
)
from cogno_vox.media.types import (
    DISABLED,
    KIND_VISION,
    NOT_CONFIGURED,
    NOT_IN_PLAN,
    TOO_LARGE,
    UNREADABLE,
    CloudAllowed,
    KeyFor,
    MediaUsage,
    OnUsage,
    Routing,
)
from cogno_vox.types import TierConfig, VoxConfig
from cogno_vox.vision import DEFAULT_VISION_PROMPT

log = logging.getLogger(__name__)

_Gate = TypeVar("_Gate")


# ── a refusal of the model, not a description ────────────────────────────────────────────────
#
# A CLOSED table of shapes in Portuguese, English and Spanish (language data, not messages), read on the
# folded text and anchored at its START: an apology, or none; the model saying it cannot; and what it cannot
# do, which has to be a verb about the media itself (describe, identify, read, see…) or «help» with it. Each
# part is a list, so a photographed note that opens with «Sorry, I can't come on Friday» is a description:
# «come» is not a verb about the media. The same words in the middle of a description are never looked at.
#
# The cost, declared: a photographed note that itself opens with «Sorry, I can't read…» is taken for a
# refusal, and the person is asked to describe it.
_APOLOGY = (r"(?:(?:desculpe|desculpa|perdao|lamento|sinto muito|infelizmente"
            r"|i'?m sorry|sorry|i apologi[sz]e|unfortunately"
            r"|lo siento|disculpa|disculpe|perdon|lamentablemente)\b[\s,.!:;-]*"
            r"(?:(?:mas|but|pero)\s+)?)?")
_CANNOT = (r"(?:(?:eu\s+)?nao\s+(?:posso|consigo|sou capaz de|e possivel)"
           r"|i(?:\s+am|'?m)\s+(?:unable|not able) to|i\s+(?:can'?t|cannot|can not|won'?t)"
           r"|(?:yo\s+)?no\s+(?:puedo|soy capaz de|es posible))")
_MEDIA_VERBS = (r"(?:fornecer|descrever|identificar|analisar|ler|transcrever|processar"
                r"|interpretar|ver|visualizar|reconhecer|resolver|extrair"
                r"|provide|describe|identify|analy[sz]e|read|transcribe|process"
                r"|interpret|see|view|recogni[sz]e|solve|extract"
                r"|proporcionar|describir|identificar|analizar|leer"
                r"|transcribir|procesar|interpretar|reconocer|resolver|extraer)")
_MEDIA_GERUNDS = (r"(?:fornecendo|descrevendo|identificando|analisando|lendo|transcrevendo"
                  r"|providing|describing|identifying|analy[sz]ing|reading|transcribing"
                  r"|processing|interpreting|recogni[sz]ing|solving|extracting"
                  r"|describiendo|identificando|analizando|leyendo|transcribiendo)")
# «help» is about the media only with this or that, with a verb about the media, or at the end of the text:
# «Sorry, I can't help at the fair» is a note.
_HELP = (r"(?:ajudar|help|assist|ayudar|ayudarte)(?:\s+(?:you|te|lhe|le))?"
         r"(?:\s+(?:com|with|con|en)\s+(?:(?:isso|isto|esta|essa|este|esse|this|that|esto|eso|ese)\b"
         r"|" + _MEDIA_GERUNDS + r"\b)"
         r"|\s+(?:(?:to|a)\s+)?" + _MEDIA_VERBS + r"\b"
         r"|\s*(?:[.!]+\s*)?$)")
_ABOUT_THE_MEDIA = r"(?:\s+(?:te|lhe|le|you))?\s+(?:" + _HELP + r"|" + _MEDIA_VERBS + r"\b)"
_REFUSAL = re.compile(r"^[\W_]*" + _APOLOGY + _CANNOT + _ABOUT_THE_MEDIA)

#: How much of a description is read for a refusal. Its opening is what decides.
_REFUSAL_HEAD = 4000


def _folded(text: str) -> str:
    """Lower case, no accents, and the apostrophe a phone writes made the plain one: the form the table above is
    written in."""
    plain = unicodedata.normalize("NFKD", text)
    plain = "".join(ch for ch in plain if not unicodedata.combining(ch)).casefold()
    return plain.replace("\u2019", "'").replace("\u02bc", "'").strip()


def is_refusal(summary: object) -> bool:
    """Did the vision model answer that it will not, or cannot, describe the media? ``summary`` is what it
    wrote. An empty one is not a refusal: nothing was said."""
    text = str(summary or "")
    # A text that was cut does not END where it was cut, and the letter keeps it from reading as if it did.
    head = text if len(text) <= _REFUSAL_HEAD else text[:_REFUSAL_HEAD] + "x"
    return _REFUSAL.match(_folded(head)) is not None


# ── which model ──────────────────────────────────────────────────────────────────────────────

#: Another name a choice may give the self-hosted tier: the server it talks to.
VISION_LOCAL_ALIASES: "frozenset[str]" = frozenset({"ollama"})

#: How many choices this process read as self-hosted, for each correction it made. The log line carries these
#: two and nothing of the choice, which a person typed.
_READ_AS_LOCAL: "dict[str, int]" = {}


def read_vision_choice(choice: object) -> "tuple[Optional[tuple[str, str]], str]":
    """A company's vision choice as ``((provider, model) | None, correction)``.

    ``correction`` is ``""`` when the choice was read as it is written, or:

    * ``ollama_prefix`` — ``"ollama:<model>"`` is ``"local:<model>"``;
    * ``bare_name`` — a name with no provider and no colon is a self-hosted model.

    A provider nobody knows is left as it is, and :func:`build_vision_config` ignores it. It may be a typing
    error in a cloud provider's name, and a model server asked for that model would answer that it has none.
    For the same reason ``"name:tag"``, which is how a model server itself writes a model, has to be written
    ``"local:name:tag"``: nothing in it says that ``name`` is not a provider."""
    text = choice.strip() if isinstance(choice, str) else ""
    if not text:
        return None, ""
    picked = split_choice(text)
    if picked is None:
        return ("local", text), "bare_name"
    if picked[0] in VISION_LOCAL_ALIASES:
        return ("local", picked[1]), "ollama_prefix"
    return picked, ""


def build_vision_config(choice: object, *, local_url: str, local_model: str, key: str = "",
                        cloud: "Collection[str]" = (), second_local_model: str = "",
                        keyless_cloud: bool = False) -> VoxConfig:
    """The vision chain of a company: its cloud choice, then the self-hosted model, then
    ``second_local_model`` on the same server when the host names one.

    A cloud choice is used only with a ``key`` and from the providers in ``cloud``.

    ``keyless_cloud=True`` keeps a cloud choice that has no key. It is UNSAFE for a host with more than one
    company: the chain then takes the provider's key from the environment of the process
    (:func:`cogno_vox.factory.vision_key_env`), so the picture leaves for that provider and the operator pays,
    also for a company whose plan does not include it."""
    names = offered(cloud)
    tiers: "list[TierConfig]" = []
    picked, correction = read_vision_choice(choice)
    if correction:
        count = _READ_AS_LOCAL[correction] = _READ_AS_LOCAL.get(correction, 0) + 1
        log.info("event=vision_choice_read_as_local shape=%s count=%d", correction, count)
    if picked:
        provider, model = picked
        if provider in LOCAL_NAMES:
            local_model = model or local_model
        elif provider in names and (key or keyless_cloud is True):
            tiers.append(TierConfig(provider=provider, model=model, base_url=cloud_tier_url(provider),
                                    api_key=key))
    if local_url:
        tiers.append(TierConfig(provider="local", model=local_model, base_url=local_url))
        if second_local_model and local_model != second_local_model:
            tiers.append(TierConfig(provider="local", model=second_local_model, base_url=local_url))
    return VoxConfig(vision_tiers=tuple(tiers))


async def model_is_served(url: str, model: str, *, timeout_s: float,
                          client: "Optional[httpx.AsyncClient]" = None) -> bool:
    """Does the model server at ``url`` have ``model``? It is asked the way Ollama lists its models and then the
    way an OpenAI-compatible server does. A model with no tag matches any tag of it. Everything that is not a
    yes is ``False``: no answer, an answer that cannot be read, a model that is not in it."""
    if not model:
        return False
    own = client if client is not None else httpx.AsyncClient(timeout=timeout_s)
    try:
        answer = await own.get(f"{url.removesuffix('/v1').rstrip('/')}/api/tags", timeout=timeout_s)
        if answer.status_code == 200:
            if any(name == model or name.startswith(f"{model}:") or model.startswith(f"{name}:")
                   for name in _listed(answer.json(), "models", "name")):
                return True
        answer = await own.get(f"{url.rstrip('/')}/models", timeout=timeout_s)
        return answer.status_code == 200 and model in _listed(answer.json(), "data", "id")
    except Exception:  # noqa: BLE001 — a server that cannot be asked does not have the model
        return False
    finally:
        if client is None:
            await own.aclose()


def _listed(answer: Any, items: str, name: str) -> "Iterator[Any]":
    return (item.get(name, "") for item in answer.get(items, []))


def arm(gate: _Gate, *, available: bool) -> "Optional[_Gate]":
    """``gate`` when the model answered, ``None`` when it did not: what a host gives its channel.

    Without a gate the channel says that it cannot read pictures. With one whose model is missing, the chain
    goes to whatever comes next and answers with a confident reading that may be wrong. Only ``True`` is a yes."""
    if available is True:
        log.info("event=vision_armed")
        return gate
    log.warning("event=vision_disarmed — the vision model did not answer; pictures are not read until the "
                "model is up and the host starts again")
    return None


# ── what the host says around a description ──────────────────────────────────────────────────


@dataclass(frozen=True)
class OriginLabels:
    """What stands in front of a description, so that whoever reads the conversation knows the words are about
    something that was sent. ``document_pages`` holds ``{total}``, ``document_partial`` holds ``{read}`` and
    ``{total}``: a document that was read only in part has to say so."""

    image: str
    video: str
    document: str
    document_pages: str
    document_partial: str

    def __post_init__(self) -> None:
        if "{total}" not in self.document_pages or "{total}" not in self.document_partial \
                or "{read}" not in self.document_partial:
            raise ValueError("document_pages needs {total}; document_partial needs {read} and {total}")

    def label(self, mime: str, pages_read: int = 0, pages_total: int = 0) -> str:
        if mime == "application/pdf" or pages_total > 0:
            if 0 < pages_read < pages_total:
                return self.document_partial.replace("{read}", str(pages_read)).replace(
                    "{total}", str(pages_total))
            if pages_total > 0:
                return self.document_pages.replace("{total}", str(pages_total))
            return self.document
        return self.video if mime.startswith("video/") else self.image


def with_origin(summary: str, labels: OriginLabels, *, mime: str = "", pages_read: int = 0,
                pages_total: int = 0) -> str:
    """``summary`` behind the label of what was sent; the label alone when there is no summary."""
    label = labels.label(mime, pages_read, pages_total)
    return f"{label} {summary}" if summary else label


def prompt_with_clause(prompt: str, clause: str) -> str:
    """``prompt`` with one more request on its own line. An empty prompt stands for the package's
    :data:`~cogno_vox.vision.DEFAULT_VISION_PROMPT`, which is written out here: a clause alone would REPLACE the
    request to describe the picture. Without a clause the prompt goes back as it came."""
    if not clause:
        return prompt
    return f"{prompt.strip() or DEFAULT_VISION_PROMPT.strip()}\n{clause}"


def vision_personas(allowed: "Iterable[str]", base: str, *, room: str = "") -> "tuple[str, ...]":
    """The personas whose settings read a picture. In a room it is the ``room``'s alone, because it is the one
    that will answer there; in private, those the person may talk to (``allowed``, in their order), or the
    company's ``base`` one."""
    return (room,) if room else tuple(allowed or ()) or (base,)


# ── the gate ─────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Seen:
    """A picture, read. Exactly one of the first two is set: ``text`` (possibly empty) is the labelled
    description; ``refusal`` is one of :data:`~cogno_vox.media.types.VISION_REFUSALS`. ``tier`` is the
    ``"<provider>:<model>"`` that wrote the description, or that refused to."""

    text: Optional[str] = field(default=None, repr=False)
    refusal: str = ""
    tier: str = ""


class VisionGate:
    """The switch, the size, the plan, the models and the ledger, behind the one call a channel makes.

    Args:
        cloud_allowed: may this company's plan spend at a cloud provider? Only ``True`` is a yes.
        on_usage: the ledger. Required; :func:`~cogno_vox.media.types.unmetered` keeps none.
        local_url, local_model: the self-hosted model. ``""`` when there is none.
        labels: what stands in front of a description.
        max_bytes: the largest media that is read.
        key_for: a company's API key for a provider.
        routing: a company's choices, under ``"vision"``. Without it everybody gets the self-hosted model.
        cloud: the providers this deployment offers.
        second_local_model, keyless_cloud: see :func:`build_vision_config`.
        make_analyzer: what turns a config into a chain.

    What the host's own callables raise is raised to the caller, except ``on_usage``.
    """

    def __init__(self, *, cloud_allowed: CloudAllowed, on_usage: OnUsage, local_url: str, local_model: str,
                 labels: OriginLabels, max_bytes: int, key_for: "Optional[KeyFor]" = None,
                 routing: "Optional[Routing]" = None, cloud: "Collection[str]" = (),
                 second_local_model: str = "", keyless_cloud: bool = False,
                 make_analyzer: "Callable[[VoxConfig], Any]" = create_vision_analyzer) -> None:
        self._cloud_allowed = cloud_allowed
        self._on_usage = ledger(on_usage)
        self._local_url, self._local_model = floor("vision", local_url, local_model)
        self._labels = labels
        self._max_bytes = positive("max_bytes", max_bytes)
        self._key_for = key_for
        self._routing = routing
        self._cloud = offered(cloud)
        self._second_local_model = second_local_model
        self._keyless_cloud = keyless_cloud
        self._make_analyzer = make_analyzer

    async def analyze(self, *, company: str, person: str, media: bytes, mime: str, enabled: bool,
                      prompt: str = "", clause: str = "", session: str = "") -> Seen:
        """What a picture shows, labelled, or why nobody looked at it.

        ``enabled`` is the persona's switch: only ``True`` reads the picture. ``prompt`` and ``clause`` are what
        the model is asked (:func:`prompt_with_clause`). A refusal of the model is still reported to the ledger,
        because the call was made. Raises :class:`~cogno_vox.ports.VisionError` when every model failed."""
        company_of(company)
        if enabled is not True:
            return Seen(refusal=DISABLED)
        if not media:
            return Seen(text="")
        if len(media) > self._max_bytes:
            return Seen(refusal=TOO_LARGE)
        cloud_ok = await self._cloud_allowed(company) is True
        routing = await self._routing(company) if self._routing is not None else {}
        choice = (routing or {}).get("vision", "")
        picked, _ = read_vision_choice(choice)
        key = ""
        if cloud_ok and picked and picked[0] in self._cloud and self._key_for is not None:
            key = await self._key_for(company, picked[0]) or ""
        config = build_vision_config(
            choice, key=key, local_url=self._local_url, local_model=self._local_model, cloud=self._cloud,
            second_local_model=self._second_local_model, keyless_cloud=self._keyless_cloud)
        if not config.vision_tiers:
            return Seen(refusal=NOT_CONFIGURED if cloud_ok else NOT_IN_PLAN)

        result = await self._make_analyzer(config).analyze(
            media, filename_or_mime=mime, prompt=prompt_with_clause(prompt, clause))
        if result is None:
            return Seen(text="")
        summary = getattr(result, "summary", "")
        text = with_origin(summary, self._labels, mime=mime,
                           pages_read=getattr(result, "pdf_pages_read", 0),
                           pages_total=getattr(result, "pdf_total_pages", 0))
        tier = tier_of(result, config.vision_tiers)
        await report(self._on_usage, MediaUsage(
            kind=KIND_VISION, company=company, person=person, session=session, tier=tier, chars=len(text),
            tokens_in=getattr(result, "tokens_in", 0), tokens_out=getattr(result, "tokens_out", 0)))
        if is_refusal(summary):
            log.info("event=vision_refused provider=%s", provider_of(tier, config.vision_tiers))
            return Seen(refusal=UNREADABLE, tier=tier)
        return Seen(text=text, tier=tier)

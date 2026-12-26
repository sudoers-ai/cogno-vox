"""cogno_vox.media.choice — a company's ``"provider:model"`` choice, and the rules both gates share."""

from __future__ import annotations

import logging
from typing import Collection, Optional, Sequence

from cogno_vox.factory import vision_base_url, vision_providers
from cogno_vox.media.types import MediaUsage, OnUsage
from cogno_vox.types import TierConfig

log = logging.getLogger(__name__)

#: How a choice names the self-hosted tier.
LOCAL_NAMES: "frozenset[str]" = frozenset({"", "local"})


def split_choice(choice: object) -> "Optional[tuple[str, str]]":
    """``"provider:model"`` → ``(provider, model)``, the provider in lower case. ``None`` for an empty choice,
    one without a provider, or one that is not a text."""
    text = choice.strip() if isinstance(choice, str) else ""
    if ":" not in text:
        return None
    provider, model = text.split(":", 1)
    return provider.strip().lower(), model.strip()


def offered(cloud: "Collection[str]") -> "frozenset[str]":
    """The cloud providers a host offers, checked: names of the package's own provider table, whose address is
    used. A single text is refused: it is a collection of letters, and none of them is a provider."""
    if not set(cloud) <= set(vision_providers()):
        raise ValueError("cloud must be a collection of provider names from vision_providers()")
    return frozenset(cloud)


def cloud_tier_url(provider: str) -> str:
    """The address of an offered provider."""
    return vision_base_url(provider)


def positive(name: str, value: object) -> int:
    """A limit that is a limit: a whole number above zero. Anything else would be no limit at all, or a
    refusal of everything, and neither is what a host that set one meant."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a whole number above zero")
    return value


def floor(name: str, url: str, model: str) -> "tuple[str, str]":
    """The address and the model of a self-hosted tier. No address is no tier; an address needs a model."""
    if url and not model:
        raise ValueError(f"{name}: a self-hosted address needs a model")
    return url, model


def ledger(on_usage: "Optional[OnUsage]") -> OnUsage:
    """The host's ledger. A gate without one is refused where it is built, and not on the invoice."""
    if not callable(on_usage):
        raise TypeError("on_usage must be a callable; pass cogno_vox.media.unmetered to keep no ledger")
    return on_usage


def company_of(company: object) -> str:
    """The company a call is for. An empty one would share its choices, its key and its bill."""
    if not isinstance(company, str) or not company.strip():
        raise ValueError("company is required")
    return company


def tier_of(result: object, tiers: "Sequence[TierConfig]") -> str:
    """The ``"<provider>:<model>"`` that did the work: what the chain says, else the tier tried first."""
    return str(getattr(result, "tier", "") or "") or f"{tiers[0].provider}:{tiers[0].model}"


def provider_of(tier: str, tiers: "Sequence[TierConfig]") -> str:
    """The provider of ``tier`` for a log line: one this chain was built with, else ``other``. Never the
    model, which may be whatever a person typed in a settings page."""
    provider = tier.split(":", 1)[0]
    return provider if provider in {t.provider for t in tiers} else "other"


async def report(on_usage: OnUsage, usage: MediaUsage) -> None:
    """Hand one call to the ledger. A ledger that fails never costs the person the message."""
    try:
        await on_usage(usage)
    except Exception as exc:  # noqa: BLE001 — the work is done; the line says the bill is short
        log.warning("event=media_usage_lost kind=%s error=%s", usage.kind, type(exc).__name__)

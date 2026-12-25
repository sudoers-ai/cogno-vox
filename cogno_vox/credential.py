"""
cogno_vox.credential — may a request carry this API key?

An HTTP client that is given a header it cannot write says so by quoting it, in its exception and in its
own trace. So the client is never given one: a key is read HERE, before there is a request, and one that no
header can carry is refused by :class:`CredentialError`, whose whole text is the fixed code
:data:`CREDENTIAL_INVALID`. A backend that meets it answers like for any tier that failed, and the chain
goes on to the next.

It does not know what a provider's keys look like, so a wrong key that a request CAN carry is sent, and the
provider answers it.
"""

from __future__ import annotations

import re

from cogno_vox.ports import VoxError

__all__ = ["CREDENTIAL_INVALID", "CredentialError", "header_credential"]

#: The text of every :class:`CredentialError`.
CREDENTIAL_INVALID = "credential_invalid"

#: A header value: printable ASCII, a space only between two other characters.
_HEADER_VALUE = re.compile(r"[\x21-\x7e](?:[\x20-\x7e]*[\x21-\x7e])?")


class CredentialError(VoxError):
    """The tier's API key is empty or holds a character no header can carry. Nothing was sent. Its text is
    :data:`CREDENTIAL_INVALID`, whatever it is built with."""

    def __init__(self, message: str = CREDENTIAL_INVALID) -> None:
        super().__init__(CREDENTIAL_INVALID)


def header_credential(key: str, *, scheme: str = "") -> str:
    """The header value that carries ``key``, after ``scheme`` and a space when there is one (``Bearer``).
    Raises :class:`CredentialError` when a header cannot carry it."""
    if isinstance(key, str) and key.strip():
        value = f"{scheme} {key}" if scheme else key
        if _HEADER_VALUE.fullmatch(value):
            return value
    raise CredentialError()

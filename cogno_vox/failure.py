"""
cogno_vox.failure — what a failed provider call is allowed to say.

An exception of the HTTP client or of a provider SDK may quote the request it is about: its URL, or the
whole value of a header. The request carries the caller's API key, so the TEXT of such an exception is
never a log value and never part of a message this package raises. What a failure says instead is the
exception's CLASS and, when the provider answered, the HTTP STATUS: ``error=<class> status=<code|none>``
in a log line, :func:`failure_text` in a message.

An exception also KEEPS the one that was being handled when it was raised (``__context__``), printed or
not. So the error that stands in for it is raised after the ``except`` block has ended, never inside it.

The key is not masked out of a text here. Masking has to know every form the key can take (as written,
percent-encoded, escaped by a ``repr``, cut at a line break), and a form nobody thought of passes.
"""

from __future__ import annotations


def failure_status(exc: BaseException) -> str:
    """The HTTP status of a failed call, for a log line: ``none`` when no answer came back.

    Two shapes are read: an ``httpx`` response, and the ``dict`` an AWS SDK error carries under the same
    name. Only an integer is a status; whatever else an exception carries there is not repeated."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        meta = response.get("ResponseMetadata")
        status = meta.get("HTTPStatusCode") if isinstance(meta, dict) else None
    else:
        status = getattr(response, "status_code", None)
    return str(status) if isinstance(status, int) and not isinstance(status, bool) else "none"


def failure_text(exc: BaseException) -> str:
    """The same two facts for a message: ``ReadTimeout``, or ``HTTPStatusError (HTTP 502)``."""
    status = failure_status(exc)
    name = type(exc).__name__
    return name if status == "none" else f"{name} (HTTP {status})"

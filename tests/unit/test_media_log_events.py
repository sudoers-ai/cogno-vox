"""Every log line of ``cogno_vox.media`` is in ``LOGGING.md`` with its level, and every one there is written."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import cogno_vox

PACKAGE = Path(cogno_vox.__file__).parent / "media"
DOCUMENT = Path(__file__).resolve().parents[2] / "LOGGING.md"
HEADING = "## Eventos do `cogno_vox.media`"


def _written() -> "set[tuple[str, str]]":
    """``(event, level)`` of each call of a logger in the sub-package."""
    found = set()
    for path in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "log":
                line = node.args[0]
                assert isinstance(line, ast.Constant), f"{path.name}:{node.lineno} is not a fixed line"
                event = re.match(r"event=(\w+)", line.value)
                assert event, f"{path.name}:{node.lineno} names no event"
                found.add((event.group(1), node.func.attr.upper()))
    return found


def _documented() -> "set[tuple[str, str]]":
    section = DOCUMENT.read_text(encoding="utf-8").split(HEADING, 1)[1].split("\n## ", 1)[0]
    return set(re.findall(r"^\| `(\w+)` \| (\w+) \|", section, flags=re.MULTILINE))


def test_the_document_and_the_code_name_the_same_lines():
    assert _written() and _written() == _documented()

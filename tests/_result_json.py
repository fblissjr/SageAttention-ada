"""Write a bench's result JSON in the suite's on-disk format.

Two-space indent, UTF-8 left unescaped, no trailing newline, and a
non-finite float written as `null`. That is the format the committed
result files already have, so old and new files compare cleanly.

The `null` is the part stdlib `json` does not do by itself: it writes a
NaN metric as a bare `NaN`, which is not JSON and which strict parsers
(jq, JavaScript) reject. A kernel that returns NaN yields exactly
that metric, so the benches that can see one write through here.

Importable as `_result_json` once `tests/` is on `sys.path`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def dumps(obj: Any) -> str:
    # allow_nan=False: a non-finite value _finite() did not reach raises here
    # rather than landing in the file as invalid JSON.
    return json.dumps(_finite(obj), indent=2, ensure_ascii=False, allow_nan=False)


def write(path: Path, obj: Any) -> None:
    path.write_text(dumps(obj), encoding="utf-8")

"""Small JSON helpers: atomic writes, and reads that never lose a broken file."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def read_json(path: Path, default: Any) -> Any:
    """Return the parsed file, or `default` if it is missing.

    A file that exists but cannot be parsed is renamed to `<name>.corrupt-<timestamp>` so that the
    next save does not silently overwrite data the user may want back.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default
    except ValueError as exc:
        backup = path.with_name(f"{path.name}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}")
        log.error("Could not parse %s (%s); moved it to %s", path, exc, backup)
        with contextlib.suppress(OSError):
            os.replace(path, backup)
        return default
    except OSError as exc:
        log.error("Could not read %s: %s", path, exc)
        return default


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON so that a crash mid-write never leaves a half-written file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise

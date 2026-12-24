"""Temp-file layer: organ outputs are stored then returned dual-track.

Spec 5.3: temp only. Files live under <tmp_root>/<pid>/, names carry a
timestamp, startup sweep removes sibling dirs untouched for a day.
Nothing here writes into the workspace or any persistent location.
"""
from __future__ import annotations

import base64
import os
import secrets
import shutil
import time
from datetime import datetime
from pathlib import Path

from .errors import InvalidArgs


# Several stdio servers can run at once (one per client session), so only
# directories untouched for this long are treated as left behind.
STALE_SECONDS = 24 * 3600


class TempStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.dir = root / str(os.getpid())
        self.dir.mkdir(parents=True, exist_ok=True)
        self._sweep_stale()

    def _sweep_stale(self) -> None:
        try:
            for sibling in self.root.iterdir():
                if (
                    sibling.is_dir()
                    and sibling.name != str(os.getpid())
                    and time.time() - sibling.stat().st_mtime > STALE_SECONDS
                ):
                    shutil.rmtree(sibling, ignore_errors=True)
        except OSError:
            pass

    def _new_path(self, tool: str, suffix: str) -> Path:
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        return self.dir / f"{tool}-{stamp}-{secrets.token_hex(3)}{suffix}"

    def save_bytes(self, tool: str, data: bytes, suffix: str) -> Path:
        path = self._new_path(tool, suffix)
        path.write_bytes(data)
        return path

    def save_b64_png(self, tool: str, b64: str) -> Path:
        try:
            raw = base64.b64decode(b64, validate=True)
        except Exception as exc:
            raise InvalidArgs(f"backend returned invalid base64 image data: {exc}") from exc
        return self.save_bytes(tool, raw, ".png")


def read_input_file(path_text: str, *, label: str = "file") -> bytes:
    """Read a local input file given by the LLM. Missing -> tool error."""
    path = Path(path_text).expanduser()
    if not path.is_file():
        raise InvalidArgs(
            f"{label} not found: {path_text}",
            hint="pass an absolute path on this machine",
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise InvalidArgs(f"cannot read {label} {path_text}: {exc}") from exc
    if not data:
        raise InvalidArgs(f"{label} is empty: {path_text}")
    return data


def wav_to_base64(path_text: str, *, label: str = "reference_audio_path") -> str:
    data = read_input_file(path_text, label=label)
    return base64.b64encode(data).decode("ascii")

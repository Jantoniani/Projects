from __future__ import annotations

from pathlib import Path


class FileWriter:
    def write(self, content: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
        return destination


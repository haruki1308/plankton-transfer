"""Harmonised label mapping across plankton datasets."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class Taxonomy:
    classes: list[str]
    rules: list[tuple[re.Pattern, Optional[str]]]
    dataset_rules: dict[str, list[tuple[re.Pattern, Optional[str]]]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Taxonomy":
        cfg = yaml.safe_load(Path(path).read_text())

        def compile_rules(items):
            out = []
            for r in items or []:
                target = r.get("class")
                if target is not None and target not in cfg["classes"]:
                    raise ValueError(f"Rule maps to unknown class '{target}'")
                out.append((re.compile(r["pattern"], re.IGNORECASE), target))
            return out

        return cls(
            classes=list(cfg["classes"]),
            rules=compile_rules(cfg.get("rules")),
            dataset_rules={k: compile_rules(v) for k, v in (cfg.get("dataset_rules") or {}).items()},
        )

    def map(self, raw_label: str, dataset: str | None = None) -> Optional[str]:
        """Return the harmonised class for a raw folder name, or None to drop it."""
        name = raw_label.strip()
        for pattern, target in self.dataset_rules.get(dataset or "", []) + self.rules:
            if pattern.search(name):
                return target
        return None

    @property
    def index(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.classes)}


def shared_classes(source_classes, target_classes) -> list[str]:
    """Classes present in both domains, in a stable order."""
    t = set(target_classes)
    return [c for c in source_classes if c in t]

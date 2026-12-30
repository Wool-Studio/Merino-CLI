# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""Parser for the Merino expert registry JSON (merino_experts.json).

Areas and L1-L5 levels are ONLY training-order metadata (per the registry's own
design rules); they are not routing stages or capability tiers.
"""
import json
from dataclasses import dataclass
from typing import List, Optional

REQUIRED_FIELDS = (
    "id", "name", "area", "training_priority", "training_order",
    "responsibility", "training_objective", "evaluation", "status",
)
VALID_AREAS = {"coding", "math", "language", "knowledge", "general_reasoning"}
VALID_LEVELS = {"L1", "L2", "L3", "L4", "L5"}


class RegistryError(Exception):
    pass


@dataclass
class Expert:
    id: str
    name: str
    area: str
    training_priority: str
    training_order: int
    responsibility: str
    training_objective: str
    evaluation: str
    status: str

    @property
    def slug(self) -> str:
        return self.id.lower().replace("_", "-")


class Registry:
    def __init__(self, raw: dict, path: str):
        self.raw = raw
        self.path = path
        self.project = raw.get("project", "Merino")
        self.schema_version = raw.get("schema_version", "?")
        self.experts: List[Expert] = []

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str) -> "Registry":
        try:
            with open(path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except FileNotFoundError:
            raise RegistryError(f"registry file not found: {path}")
        except json.JSONDecodeError as exc:
            raise RegistryError(f"invalid JSON in {path}: {exc}")
        reg = cls(raw, path)
        reg._validate_and_index()
        return reg

    def _validate_and_index(self):
        if not isinstance(self.raw, dict):
            raise RegistryError("registry root must be a JSON object")
        entries = self.raw.get("experts")
        if not isinstance(entries, list) or not entries:
            raise RegistryError("registry has no 'experts' list")
        seen_ids = set()
        for i, e in enumerate(entries):
            missing = [f for f in REQUIRED_FIELDS if f not in e]
            if missing:
                raise RegistryError(f"expert #{i} missing fields: {missing}")
            if e["area"] not in VALID_AREAS:
                raise RegistryError(f"expert {e['id']}: unknown area {e['area']!r}")
            if e["training_priority"] not in VALID_LEVELS:
                raise RegistryError(f"expert {e['id']}: unknown level {e['training_priority']!r}")
            if e["id"] in seen_ids:
                raise RegistryError(f"duplicate expert id {e['id']}")
            seen_ids.add(e["id"])
            self.experts.append(Expert(**{f: e[f] for f in REQUIRED_FIELDS}))
        # sanity check against the registry's own counts block
        counts = self.raw.get("counts", {})
        declared = counts.get("total_experts")
        if declared is not None and declared != len(self.experts):
            raise RegistryError(
                f"counts.total_experts={declared} but found {len(self.experts)} experts")

    # ------------------------------------------------------------------
    # Training order is driven purely by `training_order` (ties broken by
    # level then id so runs are deterministic). Areas/levels are metadata.
    def in_training_order(self, area: Optional[str] = None,
                          levels: Optional[List[str]] = None) -> List[Expert]:
        out = [e for e in self.experts
               if (area is None or e.area == area)
               and (levels is None or e.training_priority in levels)]
        out.sort(key=lambda e: (e.training_order, e.training_priority, e.area, e.id))
        return out

    def get(self, expert_id: str) -> Optional[Expert]:
        for e in self.experts:
            if e.id == expert_id:
                return e
        return None

    def summary(self) -> str:
        lines = [f"Project: {self.project}  (schema {self.schema_version})",
                 f"Experts: {len(self.experts)}"]
        for area in sorted({e.area for e in self.experts}):
            n = sum(1 for e in self.experts if e.area == area)
            lines.append(f"  {area:<18} {n} experts")
        return "\n".join(lines)


if __name__ == "__main__":
    import sys
    reg = Registry.load(sys.argv[1] if len(sys.argv) > 1 else "merino_experts.json")
    print(reg.summary())
    print("\nFirst 5 experts in training order:")
    for e in reg.in_training_order()[:5]:
        print(f"  {e.training_order}  {e.id:<24} {e.name}")

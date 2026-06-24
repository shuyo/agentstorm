"""Loads the bundled preset personas: the 16 section-2-1 presets (P-01..P-16)
plus the 3 F14 critic personas (P-17..P-19), 19 in total."""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

from brainstorm.personas.models import PersonaDefinition

_DATA_PACKAGE = "brainstorm.personas.data"
_DATA_FILE = "presets.json"


@lru_cache(maxsize=2)
def load_presets(include_critics: bool = True) -> tuple[PersonaDefinition, ...]:
    """Return the preset personas as validated, immutable PersonaDefinition objects.

    By default returns all 19 (the 16 section-2-1 presets P-01..P-16 plus the 3
    F14 critic personas P-17..P-19). Pass ``include_critics=False`` to get only
    the 16 base presets (audit L-17).
    """
    raw = resources.files(_DATA_PACKAGE).joinpath(_DATA_FILE).read_text(encoding="utf-8")
    records = json.loads(raw)
    presets = tuple(PersonaDefinition.model_validate(record) for record in records)
    if not include_critics:
        presets = tuple(p for p in presets if not p.critic_mode)
    return presets

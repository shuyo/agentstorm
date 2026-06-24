import re

import pytest
from pydantic import ValidationError

from brainstorm.personas import PersonaDefinition, load_presets

PRESET_ID_RE = re.compile(r"^P-\d{2}$")

REQUIRED_BASIC_FIELDS = ["age", "gender", "location", "occupation", "family", "info_sources"]
REQUIRED_JUDGMENT_FIELDS = ["priority", "risk_stance", "change_attitude"]
REQUIRED_PRESENCE_FIELDS = [
    "hobby", "hometown_trace", "motto", "biggest_failure", "influence",
    "contrasting_person", "analogy_genre", "weak_point_word", "income_feel", "talk_style",
]
REQUIRED_SPEECH_FIELDS = ["tone", "biases", "never_says"]


def test_load_presets_can_exclude_critic_personas():
    """L-17: include_critics=False returns just the 16 section-2-1 presets."""
    assert len(load_presets()) == 19                      # default: 16 base + 3 critics
    base = load_presets(include_critics=False)
    assert len(base) == 16
    assert all(not p.critic_mode for p in base)
    assert [p.id for p in base] == [f"P-{i:02d}" for i in range(1, 17)]


def test_load_presets_returns_sixteen_unique_personas():
    presets = load_presets()

    assert len(presets) == 19
    ids = [p.id for p in presets]
    assert len(set(ids)) == 19, "preset ids must be unique"
    for preset_id in ids:
        assert PRESET_ID_RE.match(preset_id), f"id {preset_id!r} does not match P-XX"
    assert ids == sorted(ids), "presets should be returned in P-01..P-19 order"
    assert ids[0] == "P-01"
    assert ids[-1] == "P-19"


def test_load_presets_is_cached_and_immutable():
    first = load_presets()
    second = load_presets()

    assert first is second, "load_presets should be cached (lru_cache)"
    assert isinstance(first, tuple), "result should be an immutable tuple"


@pytest.mark.parametrize("preset_index", range(16))
def test_each_preset_has_required_non_empty_attribute_groups(preset_index):
    preset = load_presets()[preset_index]

    assert isinstance(preset, PersonaDefinition)
    assert preset.name.strip()
    assert preset.summary.strip()
    assert preset.value_tags and all(tag.strip() for tag in preset.value_tags)

    for field in REQUIRED_BASIC_FIELDS:
        value = getattr(preset.basic, field)
        assert isinstance(value, str) and value.strip(), f"basic.{field} must be non-empty"

    for field in REQUIRED_JUDGMENT_FIELDS:
        value = getattr(preset.judgment, field)
        assert isinstance(value, str) and value.strip(), f"judgment.{field} must be non-empty"

    for field in REQUIRED_PRESENCE_FIELDS:
        value = getattr(preset.presence, field)
        assert isinstance(value, str) and value.strip(), f"presence.{field} must be non-empty"

    for field in REQUIRED_SPEECH_FIELDS:
        value = getattr(preset.speech, field)
        assert isinstance(value, str) and value.strip(), f"speech.{field} must be non-empty"


def test_persona_definition_rejects_malformed_id():
    base = load_presets()[0].model_dump()
    base["id"] = "not-a-valid-id"

    with pytest.raises(ValidationError):
        PersonaDefinition.model_validate(base)


def test_persona_definition_accepts_dynamic_persona_id_pattern():
    base = load_presets()[0].model_dump()
    base["id"] = "P-dynamic-01"

    persona = PersonaDefinition.model_validate(base)

    assert persona.id == "P-dynamic-01"

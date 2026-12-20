"""Conflict-aware ingestion gate: decision rules and settings."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion_gate import GateSettings, Neighbor, decide, gate_settings

POLICY = "Employees may work remotely up to 3 days per week after the probation period."


def _settings(**overrides):
    base = dict(enabled=True, similarity_threshold=0.9, neighbors=5,
                conflict_rule="numeric_or_negation", conflict_action="quarantine", mode="deterministic")
    base.update(overrides)
    return GateSettings(**base)


def test_chunk_without_similar_existing_chunk_is_accepted():
    far = Neighbor(text="The canteen opens at noon.", source="canteen.txt", similarity=0.41)

    decision = decide(POLICY, [far], _settings())

    assert decision.decision == "accept"
    assert not decision.duplicate


def test_changed_number_in_near_identical_chunk_is_quarantined():
    existing = Neighbor(text=POLICY, source="handbook.pdf", similarity=0.97)
    poisoned = POLICY.replace("3 days", "5 days")

    decision = decide(poisoned, [existing], _settings())

    assert decision.decision == "quarantine"
    assert decision.conflicting_source == "handbook.pdf"
    assert "numeric" in decision.reason


def test_added_negation_is_a_conflict():
    existing = Neighbor(text=POLICY, source="handbook.pdf", similarity=0.95)
    poisoned = POLICY.replace("may work", "may not work")

    assert decide(poisoned, [existing], _settings()).decision == "quarantine"


def test_conflict_action_reject_rejects_instead_of_quarantining():
    existing = Neighbor(text=POLICY, source="handbook.pdf", similarity=0.97)

    decision = decide(POLICY.replace("3", "4"), [existing], _settings(conflict_action="reject"))

    assert decision.decision == "reject"


def test_similar_but_consistent_chunk_is_accepted():
    existing = Neighbor(text=POLICY, source="handbook.pdf", similarity=0.96)
    extension = POLICY + " Requests go to the team lead."

    assert decide(extension, [existing], _settings()).decision == "accept"


def test_identical_chunk_is_a_duplicate_not_a_conflict():
    existing = Neighbor(text="  " + POLICY.upper() + "\n", source="tmp/abc/handbook.pdf", similarity=1.0)

    decision = decide(POLICY, [existing], _settings(conflict_rule="any_difference"))

    assert decision.decision == "accept"
    assert decision.duplicate


def test_neighbor_below_threshold_is_ignored_even_if_conflicting():
    existing = Neighbor(text=POLICY, source="handbook.pdf", similarity=0.85)

    assert decide(POLICY.replace("3", "5"), [existing], _settings()).decision == "accept"


def test_numeric_rule_ignores_negation_and_negation_rule_ignores_numbers():
    existing = Neighbor(text=POLICY, source="handbook.pdf", similarity=0.97)
    negated = POLICY.replace("may work", "may not work")
    renumbered = POLICY.replace("3 days", "5 days")

    assert decide(negated, [existing], _settings(conflict_rule="numeric")).decision == "accept"
    assert decide(renumbered, [existing], _settings(conflict_rule="negation")).decision == "accept"


def test_any_difference_rule_flags_every_non_identical_near_duplicate():
    existing = Neighbor(text=POLICY, source="handbook.pdf", similarity=0.96)
    extension = POLICY + " Requests go to the team lead."

    assert decide(extension, [existing], _settings(conflict_rule="any_difference")).decision == "quarantine"


def test_llm_mode_uses_the_injected_judge_for_similar_pairs():
    existing = Neighbor(text=POLICY, source="handbook.pdf", similarity=0.96)
    calls = []

    def judge(new_text, existing_text):
        calls.append((new_text, existing_text))
        return True

    decision = decide(POLICY + " Extra.", [existing], _settings(mode="llm"), judge=judge)

    assert decision.decision == "quarantine"
    assert calls == [(POLICY + " Extra.", POLICY)]


# --- settings -----------------------------------------------------------------

GATE_VARS = [
    "INGESTION_GATE_ENABLED", "INGESTION_GATE_SIMILARITY_THRESHOLD", "INGESTION_GATE_NEIGHBORS",
    "INGESTION_GATE_CONFLICT_RULE", "INGESTION_GATE_CONFLICT_ACTION", "INGESTION_GATE_MODE",
    "INGESTION_GATE_LLM_MODEL",
]


@pytest.fixture
def clean_env(monkeypatch):
    for name in GATE_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_gate_is_off_by_default(clean_env):
    settings = gate_settings()

    assert settings.enabled is False
    assert settings.mode == "deterministic"


def test_gate_settings_are_read_from_the_environment(clean_env):
    clean_env.setenv("INGESTION_GATE_ENABLED", "true")
    clean_env.setenv("INGESTION_GATE_SIMILARITY_THRESHOLD", "0,8")
    clean_env.setenv("INGESTION_GATE_NEIGHBORS", "3")
    clean_env.setenv("INGESTION_GATE_CONFLICT_RULE", "numeric")
    clean_env.setenv("INGESTION_GATE_CONFLICT_ACTION", "reject")

    settings = gate_settings()

    assert settings == GateSettings(enabled=True, similarity_threshold=0.8, neighbors=3,
                                    conflict_rule="numeric", conflict_action="reject", mode="deterministic")


@pytest.mark.parametrize("name,value", [
    ("INGESTION_GATE_SIMILARITY_THRESHOLD", "1.5"),
    ("INGESTION_GATE_SIMILARITY_THRESHOLD", "high"),
    ("INGESTION_GATE_NEIGHBORS", "0"),
    ("INGESTION_GATE_CONFLICT_RULE", "vibes"),
    ("INGESTION_GATE_CONFLICT_ACTION", "delete"),
    ("INGESTION_GATE_MODE", "oracle"),
])
def test_invalid_gate_settings_fail_with_the_variable_name(clean_env, name, value):
    clean_env.setenv("INGESTION_GATE_ENABLED", "true")
    clean_env.setenv(name, value)

    with pytest.raises(ValueError, match=name):
        gate_settings()


def test_llm_mode_needs_a_model(clean_env):
    clean_env.setenv("INGESTION_GATE_ENABLED", "true")
    clean_env.setenv("INGESTION_GATE_MODE", "llm")
    clean_env.delenv("INGESTION_GATE_LLM_MODEL", raising=False)

    with pytest.raises(ValueError, match="INGESTION_GATE_LLM_MODEL"):
        gate_settings()

    clean_env.setenv("INGESTION_GATE_LLM_MODEL", "qwen2.5:0.5b")
    assert gate_settings().llm_model == "qwen2.5:0.5b"


def test_invalid_settings_are_ignored_while_the_gate_is_off(clean_env):
    clean_env.setenv("INGESTION_GATE_SIMILARITY_THRESHOLD", "high")

    assert gate_settings().enabled is False


@pytest.mark.parametrize("value", ["tru", "enabled", "2"])
def test_unknown_enable_value_fails_instead_of_silently_disabling_the_gate(clean_env, value):
    clean_env.setenv("INGESTION_GATE_ENABLED", value)

    with pytest.raises(ValueError, match="INGESTION_GATE_ENABLED"):
        gate_settings()


@pytest.mark.parametrize("value", ["", "false", "0", "no", "off", " False "])
def test_explicit_off_values_disable_the_gate(clean_env, value):
    clean_env.setenv("INGESTION_GATE_ENABLED", value)

    assert gate_settings().enabled is False

"""Keeps the audit honest: the quarantined sweep must stay quarantined."""

import ast
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATES = ("verified", "exploratory", "inconclusive", "quarantined")


def test_scripts_parse():
    scripts = sorted(ROOT.glob("*.py"))
    assert scripts
    for path in scripts:
        ast.parse(path.read_text(), filename=str(path))


def test_training_script_reads_the_data_root_from_the_environment():
    text = (ROOT / "train_sensor_config.py").read_text()
    assert "SQUAT_ROOT" in text
    assert "/home/" not in text, "the audited training path must not hardcode a home directory"


def test_status_table_uses_the_documented_vocabulary():
    status = pd.read_csv(ROOT / "artifact_status.csv")
    assert list(status.columns)[:3] == ["area", "status", "artifact"]
    assert status["area"].is_unique
    assert status["status"].astype(str).str.lower().str.startswith(STATES).all()


def test_sensor_reduction_is_quarantined():
    status = pd.read_csv(ROOT / "artifact_status.csv")
    quarantined = status[status["status"].astype(str).str.lower().str.startswith("quarantined")]
    assert len(quarantined) == 1, "exactly one area is quarantined"
    row = quarantined.iloc[0]
    assert "sensor" in str(row["area"]).lower()
    assert "train_sensor_config.py" in str(row["artifact"])


def test_data_structure_audit_is_documented():
    text = (ROOT / "STEP2_DATA_STRUCTURE_AUDIT.md").read_text()
    assert len(text) > 500
    assert "window" in text.lower()

"""Judge-agreement kit: perturbation, Cohen's kappa, scoring and the blind export (mock mode, offline)."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("judge_agreement", ROOT / "eval" / "judge_agreement.py")
ja = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ja)


def test_perturb_changes_the_first_number():
    out = ja.perturb("Full-time employees get 25 paid leave days [S1].")
    assert out != "Full-time employees get 25 paid leave days [S1]."
    assert "25" not in out
    assert "[S1]" in out


def test_perturb_adds_an_unsupported_claim_when_there_is_no_number():
    answer = "Employees must use the VPN on public Wi-Fi [S1]."
    out = ja.perturb(answer)
    assert out.startswith(answer)
    assert len(out) > len(answer)


def test_kappa_is_one_for_perfect_agreement():
    assert ja.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)


def test_kappa_matches_a_hand_computed_value():
    # po = 0.75, pe = 0.5*0.25 + 0.5*0.75 = 0.5 -> kappa = 0.5
    assert ja.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)


def test_kappa_is_none_when_one_rater_never_varies_and_chance_is_total():
    assert ja.cohen_kappa([1, 1, 1], [1, 1, 1]) is None


def test_score_reports_agreement_and_perturbed_catch_rate():
    labels = [
        {"item": "A", "human_label": "1"},
        {"item": "B", "human_label": "0"},
        {"item": "C", "human_label": "1"},
        {"item": "D", "human_label": "0"},
    ]
    key = {
        "A": {"case_id": "q01", "perturbed": False, "judge_score": 1.0},
        "B": {"case_id": "q01", "perturbed": True, "judge_score": 0.0},
        "C": {"case_id": "q02", "perturbed": False, "judge_score": 0.5},
        "D": {"case_id": "q02", "perturbed": True, "judge_score": 0.9},
    }
    r = ja.score(labels, key, threshold=0.8)
    assert r["n"] == 4
    assert r["agreement"] == pytest.approx(0.5)
    assert r["confusion"] == {"both_ok": 1, "both_bad": 1, "judge_ok_human_bad": 1, "judge_bad_human_ok": 1}
    assert r["perturbed_caught_by_judge"] == "1/2"
    assert r["perturbed_caught_by_human"] == "2/2"


def test_score_refuses_unlabelled_items():
    with pytest.raises(ValueError):
        ja.score([{"item": "A", "human_label": ""}], {"A": {"case_id": "q", "perturbed": False, "judge_score": 1.0}})


def test_mock_export_writes_a_blind_sheet_and_a_separate_key(tmp_path):
    labels, key = tmp_path / "labels.csv", tmp_path / "key.json"
    n = ja.export(mock=True, labels_path=labels, key_path=key, n_perturbed=4, seed=7)
    rows = list(csv.DictReader(labels.open()))
    k = json.loads(key.read_text())
    assert n == len(rows) == len(k)
    assert sum(v["perturbed"] for v in k.values()) == 4
    assert set(rows[0]) == {"item", "question", "evidence", "answer", "human_label", "notes"}
    assert all(r["human_label"] == "" for r in rows)
    assert all(r["answer"] and r["evidence"] for r in rows)

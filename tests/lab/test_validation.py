"""Predicted against measured failure loads (pedido 38)."""

import pytest
import yaml

from fea3d.lab.validation import applied_load, by_material, main, read_cases


def results(folder, sf, force=(0.0, 0.0, -10.0), material="pla"):
    folder.mkdir(parents=True)
    value = "(" + ", ".join(f"{v:g}" for v in force) + ") N"
    summary = {
        "load_case": "bend",
        "safety_factor": {"low": 0.7 * sf, "nominal": sf, "high": 1.3 * sf},
        "inputs": {
            "material": {"id": material},
            "load_cases": [
                {
                    "name": "bend",
                    "items": [
                        {"name": "wall", "kind": "fixed", "value": "", "faces": 2},
                        {"name": "tip", "kind": "force", "value": value, "faces": 2},
                    ],
                }
            ],
        },
    }
    (folder / "results.yaml").write_text(yaml.safe_dump(summary))


def test_validation_cases(tmp_path, capsys):
    results(tmp_path / "a", 4.0)
    results(tmp_path / "b", 5.0, force=(3.0, 4.0, 0.0))
    results(tmp_path / "c", 2.0, material="petg")
    cases_file = tmp_path / "cases.yaml"
    cases_file.write_text(
        yaml.safe_dump(
            {
                "cases": [
                    {"name": "A", "results": "a", "measured_failure_n": 44},
                    {"name": "B", "results": "b", "measured_failure_n": 20},
                    {"name": "C", "results": "c", "measured_failure_n": 10},
                ]
            }
        )
    )
    cases = read_cases(cases_file)
    assert [c.predicted for c in cases] == pytest.approx([40.0, 25.0, 20.0])
    assert cases[0].ratio == pytest.approx(1.1)
    assert cases[0].inside
    assert not cases[2].inside  # 10 N against 14-26 N
    summary = by_material(cases)
    assert summary["pla"]["cases"] == 2
    assert summary["pla"]["mean_ratio"] == pytest.approx((1.1 + 0.8) / 2)
    assert main([str(cases_file)]) == 0
    assert "inside the interval" in capsys.readouterr().out


def test_applied_load_from_the_inputs():
    summary = {"load_case": "x", "inputs": {"load_cases": [
        {"name": "x", "items": [{"kind": "force", "value": "(3, 4, 0) N"}]},
        {"name": "y", "items": [{"kind": "force", "value": "(100, 0, 0) N"}]},
    ]}}  # fmt: skip
    assert applied_load(summary) == pytest.approx(5.0)

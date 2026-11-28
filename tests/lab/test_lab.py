"""The test bench and the analysis of tensile tests (pedidos 32-33)."""

import math

import numpy as np
import pytest
import yaml

from fea3d.lab.analysis import (
    Specimen,
    analyse,
    k_fractile,
    main,
    read_test,
    statistic,
)
from fea3d.lab.bench import BenchError, Info, Sample, break_detector, parse_line, record

SPECIMEN = Specimen(width=5.0, thickness=2.0, gauge_length=25.0)  # ISO 527-2 1BA-like


def test_bench_lines():
    assert parse_line("D,1200,84567,12.34567,0.12345\n") == Sample(1200, 84567, 12.34567, 0.12345)
    assert parse_line("I,FEA3D-bench,1.0.0,2.5e-05,-1234,0.005") == Info(
        "1.0.0", 2.5e-05, -1234, 0.005
    )
    assert parse_line("OK,T,-1234") == "T,-1234"
    assert parse_line("# help") is None
    assert parse_line("D,garbled") is None
    with pytest.raises(BenchError, match="unknown command"):
        parse_line("ERR,unknown command X")


def synthetic_lines(E=2500.0, strength=45.0, rate=0.01):
    """A brittle PLA-like test: linear to 1 % strain, softer to the peak, then it breaks."""
    lines = ["I,FEA3D-bench,1.0.0,1e-05,0,0.005", "OK,S"]
    ms = 0
    for d in np.arange(0, 1.0, rate):
        strain = d / SPECIMEN.gauge_length
        stress = E * strain if strain < 0.01 else E * 0.01 + 0.2 * E * (strain - 0.01)
        lines.append(f"D,{ms},0,{stress * SPECIMEN.area:.5f},{d:.5f}")
        ms += 12
        if stress >= strength:
            break
    lines += [f"D,{ms + 12},0,{0.1:.5f},{d + rate:.5f}", "D,9999,0,0,0"]
    return lines


def test_record_until_it_breaks(tmp_path):
    path = tmp_path / "test.csv"
    count = record(synthetic_lines(), path, break_detector())
    force, _ = read_test(path)
    assert len(force) == count
    assert force[-1] < 0.5 * force.max()  # the drop is the last sample kept
    assert path.read_text().splitlines()[0] == "time_s,force_n,displacement_mm"


def test_modulus_and_strength(tmp_path):
    path = tmp_path / "a.csv"
    record(synthetic_lines(E=2500.0), path)
    force, displacement = read_test(path)
    result = analyse(force, displacement, SPECIMEN, name="a")
    assert result.modulus == pytest.approx(2500, rel=1e-3)
    assert result.strength == pytest.approx(force.max() / SPECIMEN.area)
    assert 0 < result.strain_at_break < 0.05
    with pytest.raises(ValueError, match="fewer than 3 points"):
        analyse(force[:2], displacement[:2], SPECIMEN)


def test_characteristic_value():
    assert k_fractile(5) == 2.33
    assert k_fractile(7) == pytest.approx(2.09, abs=0.02)  # between 6 and 8
    assert k_fractile(1000) == pytest.approx(1.64, abs=0.01)
    s = statistic([50.0, 48.0, 52.0, 47.0, 53.0])
    assert s.mean == 50.0
    assert s.std == pytest.approx(np.std([50, 48, 52, 47, 53], ddof=1))
    assert s.characteristic == pytest.approx(50 - 2.33 * s.std)
    assert math.isnan(statistic([1.0, 2.0]).characteristic)


def test_command_line(tmp_path, capsys):
    paths = []
    for k, E in enumerate((2400.0, 2500.0, 2600.0)):
        path = tmp_path / f"s{k}.csv"
        record(synthetic_lines(E=E), path)
        paths.append(str(path))
    out = tmp_path / "summary.yaml"
    args = ["analyse", *paths, "--width", "5", "--thickness", "2", "--gauge", "25"]
    assert main([*args, "--yaml", str(out)]) == 0
    assert "characteristic (5 %)" in capsys.readouterr().out
    data = yaml.safe_load(out.read_text())
    assert data["summary"]["modulus"]["mean"] == pytest.approx(2500, rel=1e-3)

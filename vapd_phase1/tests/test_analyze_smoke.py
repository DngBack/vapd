from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from vapd_phase1.analyze_results import main as analyze_main


def test_analyze_runs_on_fixture(tmp_path, monkeypatch):
    fixture_dir = Path(__file__).resolve().parent / "fixtures"
    out_dir = tmp_path / "plots"
    out_dir.mkdir()

    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_results",
            "--results-dir",
            str(fixture_dir),
            "--out-dir",
            str(out_dir),
        ],
    )
    analyze_main()
    assert (out_dir / "plot_accepted_per_round.png").exists()

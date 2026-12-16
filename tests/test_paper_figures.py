"""Paper figures: shared arm styles, the method diagrams and the collapse figure (E7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jncm.levels import get_level_schedule
from scripts import plot_diagrams, plot_fig_a, plot_fig_b, plot_fig_d
from scripts.paper_results import DEFAULT_ARMS
from scripts.paper_style import ARM_STYLES, arm_style

TOK = 655_360_000


def _run(root: Path, run_id: str, agree: list[float], h: float = 4.0) -> None:
    eval_dir = root / run_id / "eval"
    eval_dir.mkdir(parents=True)
    for index, value in enumerate(agree, start=1):
        step = index * 1000
        record = {
            "run_id": run_id, "step": step, "fraction": index / len(agree),
            "total_positions": TOK + step * 1024 * 128,
            "n_samples": 256, "n_seeds": 5, "ppl_mean": 40.0 / index, "ppl_std": 0.5,
            "h_gpt2_mean": h, "h_dataset_mean": h, "unique_frac_mean": 1.0,
            "pairwise_agree_mean": value, "n_params_total": 1,
        }
        (eval_dir / f"step_{step:06d}.json").write_text(json.dumps(record),
                                                       encoding="utf-8")
    (root / run_id / "DONE").write_text("{}", encoding="utf-8")


def _all_arms(root: Path) -> None:
    for _, run_id in DEFAULT_ARMS:
        _run(root, run_id, [0.02, 0.6] if "regress" in run_id else [0.02, 0.02])


def test_every_arm_has_its_own_color_and_marker() -> None:
    arms = [arm_style(label) for label, _ in DEFAULT_ARMS]
    assert len({a.color for a in arms}) == len(arms)
    assert len({a.marker for a in arms}) == len(arms)


def test_unknown_arm_gets_a_style_no_paper_arm_uses() -> None:
    extra = arm_style("a new arm", index=0)
    assert extra.color not in {s.color for s in ARM_STYLES.values()}


def test_figures_a_b_and_d_share_one_style_per_arm(tmp_path: Path) -> None:
    _all_arms(tmp_path)
    fig_a = {s["label"]: s["color"] for s in plot_fig_a.arm_series(tmp_path, DEFAULT_ARMS)}
    fig_d = {s["label"]: s["color"] for s in plot_fig_d.load(tmp_path, DEFAULT_ARMS)}
    assert fig_a == fig_d == {label: arm_style(label).color for label, _ in DEFAULT_ARMS}
    for entry in plot_fig_b.collect_r2(tmp_path, plot_fig_b.R2_ARMS):
        assert entry["color"] == arm_style(entry["label"]).color


def test_fig_a_marks_only_the_collapsed_milestones(tmp_path: Path, monkeypatch) -> None:
    kept: list = []
    monkeypatch.setattr(plot_fig_a.plt, "close", kept.append)
    _all_arms(tmp_path)
    plot_fig_a.plot(plot_fig_a.arm_series(tmp_path, DEFAULT_ARMS), tmp_path / "a.png")
    for ax in kept[-1].axes:
        marks = [line for line in ax.lines if line.get_gid() == "collapsed"]
        assert [len(line.get_xdata()) for line in marks] == [1]


def test_fig_d_reads_the_records_and_flags_collapse(tmp_path: Path, capsys) -> None:
    _all_arms(tmp_path)
    out = tmp_path / "d.png"
    assert plot_fig_d.main(["--results", str(tmp_path), "--out", str(out)]) == 0
    assert out.stat().st_size > 0
    printed = capsys.readouterr().out
    assert "continuous + regression step 2000: collapsed (pairwise_agree 0.600)" in printed
    assert printed.count("collapsed") == 1


def test_fig_d_refuses_a_missing_run(tmp_path: Path) -> None:
    _run(tmp_path, "gen_vq_ce_dev", [0.02])
    with pytest.raises(FileNotFoundError, match="gen_noisy_flow_dev"):
        plot_fig_d.load(tmp_path, DEFAULT_ARMS)


def test_fig_d_refuses_a_record_without_entropy(tmp_path: Path) -> None:
    _all_arms(tmp_path)
    path = tmp_path / "gen_vq_ce_dev" / "eval" / "step_001000.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["h_gpt2_mean"]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="h_gpt2"):
        plot_fig_d.load(tmp_path, DEFAULT_ARMS)


def test_diagram_values_come_from_the_dev_config() -> None:
    values = plot_diagrams.method_values(plot_diagrams.DEV_CONFIG)
    assert values.levels == get_level_schedule(128, 12)
    assert values.codebook == 4096 and values.code_width == 8
    assert values.sigma == pytest.approx(0.4)
    assert values.vq_bits == pytest.approx(12.0)
    assert values.noisy_bits == pytest.approx(11.43, abs=0.005)
    assert values.flow_steps == 8


def test_diagrams_are_written(tmp_path: Path) -> None:
    assert plot_diagrams.main(["--out_dir", str(tmp_path)]) == 0
    names = sorted(p.name for p in tmp_path.glob("*.png"))
    assert names == ["diagram_codes.png", "diagram_hierarchy.png", "diagram_jepa.png"]
    assert all((tmp_path / name).stat().st_size > 10_000 for name in names)


def test_hierarchy_draws_one_cell_per_code(tmp_path: Path, monkeypatch) -> None:
    kept: list = []
    monkeypatch.setattr(plot_diagrams.plt, "close", kept.append)
    values = plot_diagrams.method_values(plot_diagrams.DEV_CONFIG)
    plot_diagrams.draw_hierarchy(values, tmp_path / "h.png")
    cells = [p for p in kept[-1].axes[0].patches if p.get_gid() == "code"]
    assert len(cells) == sum(values.levels) == 774


def test_fig_b_can_draw_the_predictor_panel_alone(tmp_path: Path, monkeypatch) -> None:
    """Its left panel repeats Figure C (review 2026-11-26 m3), so the paper drops it."""
    kept: list = []
    monkeypatch.setattr(plot_fig_b.plt, "close", kept.append)
    entry = {"label": "continuous + flow", "run_id": "r", "values": [0.1, 0.5], "step": 1,
             "reasons": [], "color": "#f47230", "marker": "s"}
    for alone, panels in ((False, 2), (True, 1)):
        plot_fig_b.plot([entry], [entry], tmp_path / "b.png", r2_alone=alone)
        assert len(kept[-1].axes) == panels
    assert "R^2" in kept[-1].axes[0].get_ylabel()

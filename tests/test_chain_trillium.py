"""scripts/slurm/chain.sh on Trillium (JNCM_SITE=trillium).

Trillium's sbatch is a wrapper that knows no --gres (GPU jobs say
--gpus-per-node=1), refuses --mem and refuses CPU-only jobs on the GPU
scheduler (all probed with `sbatch --test-only` on trig-login01, 2026-12-06).
So there every job asks for --gpus-per-node=1 and every template reaches
sbatch on stdin without its #SBATCH --gres and --mem lines. FIR and Nibi
(JNCM_SITE unset) keep their output; tests/test_chain_sh.py covers that.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

CHAIN = Path("scripts/slurm/chain.sh")
TEMPLATES = [
    Path("scripts/slurm/tok.sbatch"),
    Path("scripts/slurm/gen.sbatch"),
    Path("scripts/slurm/jepa.sbatch"),
    Path("scripts/slurm/eval.sbatch"),
    Path("scripts/slurm/merge.sbatch"),
]
# What Trillium's wrapper refuses in a job script: --gres (unknown option) and
# any memory request (--mem, --mem-per-cpu, --mem-per-gpu).
REFUSED = re.compile(r"^#SBATCH\s+--(gres|mem)")


def _working_bash() -> str | None:
    candidates = [shutil.which("bash"), shutil.which("bash.exe")]
    if os.name == "nt":
        candidates += [
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ]
    for candidate in candidates:
        if not candidate:
            continue
        probe = subprocess.run([candidate, "-c", "echo ok"], capture_output=True, text=True)
        if probe.returncode == 0 and "ok" in probe.stdout:
            return candidate
    return None


BASH = _working_bash()

pytestmark = pytest.mark.skipif(BASH is None, reason="no working bash on this host")


def _env(site: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"SBATCH_ACCOUNT", "SETS", "JNCM_SITE"}
    }
    env["SBATCH_ACCOUNT"] = "def-test"
    env["JNCM_FORBID_RESULTS_UNDER"] = "/jncm-test-no-such-prefix"
    if site is not None:
        env["JNCM_SITE"] = site
    env.update(extra or {})
    return env


def _run(args: list[str], site: str | None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [BASH, str(CHAIN)] + args,
        env=_env(site),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )


def _sbatch_lines(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if line.startswith("sbatch")]


def _submit(args: list[str], tmp_path: Path, site: str | None) -> tuple[
    subprocess.CompletedProcess, list[str], list[str]
]:
    """chain.sh --submit against an sbatch stub that records argv and stdin."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "sbatch.log"
    stub = bindir / "sbatch"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        "touch \"$FAKE_SBATCH_LOG\"\n"
        "echo \"$*\" >> \"$FAKE_SBATCH_LOG\"\n"
        "n=$(wc -l < \"$FAKE_SBATCH_LOG\")\n"
        "cat > \"$FAKE_SBATCH_DIR/stdin_$n.txt\"\n"
        "echo \"Submitted batch job $((1000 + n))\"\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    env = _env(
        site,
        {
            "FAKE_SBATCH_LOG": str(log),
            "FAKE_SBATCH_DIR": str(tmp_path),
            "PATH": str(bindir) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    result = subprocess.run(
        [BASH, str(CHAIN)] + args + ["--submit"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    calls = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
    stdins = [
        (tmp_path / f"stdin_{i}.txt").read_text(encoding="utf-8")
        for i in range(1, len(calls) + 1)
    ]
    return result, calls, stdins


def _without_refused(template: Path) -> list[str]:
    lines = template.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if not REFUSED.match(line)]


def test_an_unknown_site_is_refused() -> None:
    result = _run(["scripts/slurm/gen.sbatch", "1"], site="narval")

    assert result.returncode == 2
    assert "JNCM_SITE" in result.stderr
    assert result.stdout == ""


def test_an_empty_site_prints_what_an_unset_site_prints() -> None:
    args = ["scripts/slurm/eval.sbatch", "2", "--export=ALL,RUN_ID=x", "--merge-after"]

    unset = _run(args, site=None)
    empty = _run(args, site="")

    assert unset.returncode == 0, unset.stderr
    assert empty.returncode == 0, empty.stderr
    assert empty.stdout == unset.stdout
    assert all("--gres=gpu:h100:1" in line for line in _sbatch_lines(unset.stdout)[:2])


def test_trillium_dry_run_asks_for_one_gpu_per_node_and_never_gres() -> None:
    result = _run(
        ["scripts/slurm/gen.sbatch", "2", "--export=ALL,RUN_ID=gen_x"], site="trillium"
    )

    assert result.returncode == 0, result.stderr
    lines = _sbatch_lines(result.stdout)
    assert len(lines) == 2
    for line in lines:
        # The template goes in on stdin, and the dry run says so after the "<".
        command, _, stdin = line.partition(" < ")
        assert stdin == "scripts/slurm/gen.sbatch (without its #SBATCH --gres/--mem lines)"
        assert "--gpus-per-node=1" in command
        assert "--gres" not in command
        assert "--mem" not in command
        assert ".sbatch" not in command
    assert "--dependency=afterany:<JOB_1>" in lines[1]


def test_trillium_refuses_an_explicit_gres() -> None:
    result = _run(
        ["scripts/slurm/gen.sbatch", "1", "--gres=gpu:h100:1"], site="trillium"
    )

    assert result.returncode == 2
    assert "--gpus-per-node" in result.stderr
    assert result.stdout == ""


def test_trillium_submit_sends_the_template_on_stdin_without_gres_and_mem(
    tmp_path: Path,
) -> None:
    result, calls, stdins = _submit(
        ["scripts/slurm/gen.sbatch", "2", "--export=ALL,RUN_ID=gen_x"], tmp_path, "trillium"
    )

    assert result.returncode == 0, result.stderr
    assert "CHAIN_JOB_IDS=1001 1002" in result.stdout
    assert len(calls) == 2
    for call, text in zip(calls, stdins):
        assert "--gpus-per-node=1" in call
        assert "--gres" not in call
        assert not call.endswith(".sbatch"), call
        assert text.splitlines() == _without_refused(Path("scripts/slurm/gen.sbatch"))
    assert "--dependency=afterany:1001" in calls[1]


def test_trillium_merge_asks_for_one_gpu_and_waits_for_the_eval(tmp_path: Path) -> None:
    result, calls, stdins = _submit(
        ["scripts/slurm/eval.sbatch", "1", "--export=ALL,RUN_ID=gen_x", "--array=0-4",
         "--merge-after"],
        tmp_path,
        "trillium",
    )

    assert result.returncode == 0, result.stderr
    assert "MERGE_JOB_ID=1002" in result.stdout
    eval_call, merge_call = calls
    assert "--array=0-4" in eval_call
    assert "--gpus-per-node=1" in merge_call
    assert "--dependency=afterok:1001" in merge_call
    assert "RUN_ID=gen_x" in merge_call
    for flag in ("--gres", "--time", "--array"):
        assert flag not in merge_call, (flag, merge_call)
    assert stdins[1].splitlines() == _without_refused(Path("scripts/slurm/merge.sbatch"))


def test_off_trillium_nothing_goes_through_stdin(tmp_path: Path) -> None:
    result, calls, stdins = _submit(
        ["scripts/slurm/gen.sbatch", "1", "--export=ALL,RUN_ID=gen_x"], tmp_path, None
    )

    assert result.returncode == 0, result.stderr
    assert calls[0].endswith("scripts/slurm/gen.sbatch")
    assert "--gres=gpu:h100:1" in calls[0]
    assert stdins == [""]


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: p.name)
def test_every_template_reaches_trillium_without_only_its_refused_lines(
    tmp_path: Path, template: Path
) -> None:
    """Only the refused #SBATCH lines go; the shebang, job name and body stay."""
    result, calls, stdins = _submit(
        [str(template).replace("\\", "/"), "1", "--export=ALL,RUN_ID=x"], tmp_path, "trillium"
    )

    assert result.returncode == 0, result.stderr
    sent = stdins[0].splitlines()
    original = template.read_text(encoding="utf-8").splitlines()
    assert sent[0].startswith("#!")
    assert any(line.startswith("#SBATCH --job-name=") for line in sent)
    assert not any(REFUSED.match(line) for line in sent)
    assert len(sent) < len(original)
    assert sent == [line for line in original if not REFUSED.match(line)]

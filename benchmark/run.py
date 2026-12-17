"""Run only in an isolated environment. Both implementations execute local code."""

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import agent
from benchmark import baseline
from config import Config, Stats
from tools import child_env

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "fixture"


def verify(cfg: Config) -> None:
    """Run independent checks and the submitted regression test."""
    with TemporaryDirectory() as tmp:
        for source in Path.cwd().glob("*.py"):
            if source.name in {"conftest.py", "test_app.py", "verify.py"}:
                continue

            if source.is_file() and not source.is_symlink():
                shutil.copyfile(source, Path(tmp) / source.name)

        shutil.copy(ROOT / "verify.py", tmp)
        shutil.copy(FIXTURE / "test_app.py", tmp)

        pytest = [sys.executable, "-m", "pytest", "-q"]
        for tests in (["test_app.py", "verify.py"], ["test_regression.py"]):
            subprocess.run(
                [*pytest, *tests],
                cwd=tmp,
                env=child_env(),
                timeout=cfg.timeout,
                check=True,
            )

        original = shutil.copytree(
            FIXTURE,
            Path(tmp) / "original",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        shutil.copy(Path(tmp) / "test_regression.py", original)
        result = subprocess.run(
            [*pytest, "test_regression.py"],
            cwd=original,
            check=False,
            env=child_env(),
            timeout=cfg.timeout,
        )
        if result.returncode != 1:
            raise ValueError(
                "Regression tests must fail on the original task (pytest exit 1)"
            )


def trial(run: Callable, cfg: Config) -> Stats:
    """Run one agent on a clean copy of the task."""
    stats = dict(agent.metrics(), success=False)
    with TemporaryDirectory() as tmp:
        work = shutil.copytree(
            FIXTURE, Path(tmp) / "task", ignore=shutil.ignore_patterns("__pycache__")
        )

        try:
            with chdir(work):
                run(Path("task.md").read_text(), cfg, stats)
                verify(cfg)
            stats["success"] = True
        except (
            OSError,
            ValueError,
            RuntimeError,
            TypeError,
            LookupError,
            subprocess.SubprocessError,
        ) as exc:
            stats["error"] = str(exc)

    stats["compaction_triggered"] = stats["compactions"] > 0
    return stats


def benchmark_config() -> Config:
    """Set common context limits for both agents."""
    return Config(context_window=3072, max_output_tokens=768, summary_tokens=256)


def main() -> None:
    """Compare both agents and save their results."""
    cfg = benchmark_config()
    if not cfg.model or not cfg.base_url:
        sys.exit("Set LLM_MODEL and LLM_BASE_URL")

    results = {"baseline": trial(baseline.run, cfg), "optimized": trial(agent.run, cfg)}
    Path("results.json").write_text(json.dumps(results, indent=2))
    if not results["optimized"]["compaction_triggered"]:
        print("Compaction was not exercised. Repeat both trials with a smaller window.")


if __name__ == "__main__":
    main()

"""Run the whole project in order: both tools' three scripts, then the comparison.

    python run_all.py

Each step runs inside its own tool folder, exactly as it could be run by hand, and its console
output is saved next to it as log_<step>.txt. The run stops at the first step that fails.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = str(Path("..") / "input" / "MLNN_assignment_data_2026A.xlsx")
STEPS = [
    ("prepare_data", ["prepare_data.py", "--input", DATA]),
    ("train_models", ["train_models.py"]),
    ("evaluate_models", ["evaluate_models.py"]),
]


def run(folder, label, arguments):
    """Run one script in `folder`, save its output, and stop the whole run if it fails."""
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore")
    started = time.time()
    done = subprocess.run([sys.executable, *arguments], cwd=folder, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    (folder / f"log_{label}.txt").write_text(done.stdout + done.stderr, encoding="utf-8")
    status = "ok" if done.returncode == 0 else "FAILED"
    print(f"{folder.name:<8} {label:<16} {status}  ({time.time() - started:.0f} s)")
    if done.returncode:
        print(done.stderr[-2000:])
        sys.exit(done.returncode)


def main():
    for tool in ("ChatGPT", "Claude"):
        for label, arguments in STEPS:
            run(ROOT / tool, label, arguments)
    run(ROOT, "compare_tools", ["compare_tools.py"])
    print("\nFinished. Report figures and checks are in report_outputs/.")


if __name__ == "__main__":
    main()

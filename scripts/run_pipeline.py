"""Run the pipeline in order: the data steps, then the baselines and model selection.

    python scripts/run_pipeline.py                   # every step except the test evaluation
    python scripts/run_pipeline.py --from forecasts  # start at a step (e.g. after changing forecast features)
    python scripts/run_pipeline.py --only dataset    # just one step
    python scripts/run_pipeline.py --only test       # the test evaluation: only ever run on its own

The test evaluation is deliberately left out of --from and full runs, so the test set is never
re-scored by accident (the model settings are frozen before it is scored). It must be asked for
with --only test.

Every download is cached under data/raw/, so re-running only re-downloads what is missing and
rebuilds the processed tables (about a minute when everything is cached). The first full run
takes about 2-3 hours, almost all of it the Kalshi price download.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("catalogue", "build_catalogue.py", "market catalogue (brackets, outcomes)"),
    ("labels", "build_labels.py", "official daily highs (labels)"),
    ("prices", "fetch_prices.py", "download Kalshi hourly prices"),
    ("snapshots", "build_snapshots.py", "market snapshots at 10:00 / 13:00"),
    ("forecasts", "build_forecasts.py", "forecast features"),
    ("observations", "build_observations.py", "observations so far"),
    ("dataset", "build_dataset.py", "modelling tables and splits"),
    ("baselines", "train_baselines.py", "baselines on validation"),
    ("model", "train_model.py", "proposed model on validation; freezes results/final_config.yaml"),
]
TEST_STEP = ("test", "evaluate_test.py", "ONE-TIME evaluation on the test window")


def main():
    names = [s[0] for s in STEPS]
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--from", dest="start", choices=names, help="first step to run")
    g.add_argument("--only", choices=names + [TEST_STEP[0]], help="run just this step")
    args = ap.parse_args()

    if args.only == TEST_STEP[0]:
        todo = [TEST_STEP]
    elif args.only:
        todo = [s for s in STEPS if s[0] == args.only]
    elif args.start:
        todo = STEPS[names.index(args.start):]
    else:
        todo = STEPS
    run(todo)


def run(todo):
    for name, script, what in todo:
        print(f"\n=== {name}: {what} ({script})", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT)
        if r.returncode != 0:
            print(f"\n{name} failed (exit {r.returncode}). Fix it, then resume with --from {name}.")
            sys.exit(r.returncode)
        print(f"--- {name} done in {time.time() - t0:.0f}s", flush=True)
    print("\nPipeline finished. Run `python -m pytest` to check everything.")


if __name__ == "__main__":
    main()

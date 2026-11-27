"""etchAnalyzer: Part 1, pre- vs post-etch SEM comparison of Wafer 1 (TGAP).

Usage (from the folder holding etchAnalyzer, or anywhere):
  etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/run.py                 # every step whose output is missing
  etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/run.py analyze summarize  # just these steps
  etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/run.py --force         # every step, again
  ... run.py -o DIR                                                        # write to DIR instead

Steps, in order: pairs, labels, train, analyze, summarize, spatial.
Training takes about 40 minutes on the CPU and is skipped while OUT/work/model/unet.pt exists.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import config  # noqa: E402

STEPS = {  # step: (module, output that marks it done)
    "pairs": ("pairs", "work/pairs.csv"),
    "labels": ("labels", "work/labels_qc.csv"),
    "train": ("train", "work/model/unet.pt"),
    "analyze": ("analyze", "metrics.csv"),
    "summarize": ("summarize", "summary_width_by_grid.csv"),
    "spatial": ("spatial", "meeting_report.md"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", help=f"steps to run: {', '.join(STEPS)} (default: the missing ones, in order)")
    ap.add_argument("--force", action="store_true", help="run the steps even if their outputs exist")
    ap.add_argument("-o", "--out", type=Path, help=f"output folder (default: {config.OUT})")
    ap.add_argument("--pre-dir", type=Path, help="Extracted pre-etch image folder")
    ap.add_argument("--post-dir", type=Path, help="Extracted post-etch image folder")
    ap.add_argument("--msr", type=Path, help="Post-etch Hitachi .msr file")
    args = ap.parse_args()
    if unknown := [s for s in args.steps if s not in STEPS]:
        ap.error(f"unknown step(s): {', '.join(unknown)}")
    if args.out:
        config.OUT = args.out.resolve()
    for kind in ("pre", "post"):
        if value := getattr(args, kind + "_dir"):
            config.IMAGES[kind] = value.resolve()
    if args.msr:
        config.POST_MSR = args.msr.resolve()
    print(f"output: {config.OUT}")
    chosen = args.steps or list(STEPS)
    upstream_ran = False
    for step in STEPS:
        if step not in chosen:
            continue
        module, done = STEPS[step]
        current_schema = True
        if step in ("pairs", "analyze") and (config.OUT / done).exists():
            with (config.OUT / done).open(newline="", encoding="utf-8") as stream:
                fields = next(csv.reader(stream), [])
            current_schema = {"pre_wafer_x_um", "post_nm_per_px"}.issubset(fields)
        if not args.steps and not args.force and not upstream_ran and current_schema and (config.OUT / done).exists():
            print(f"{step}: done already ({done})")
            continue
        t0 = time.time()
        __import__(module).main()
        upstream_ran = True
        print(f"{step}: {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

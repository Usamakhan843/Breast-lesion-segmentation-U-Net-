"""End-to-end BUSI segmentation pipeline. Single entry point.

Run the whole thing:
    python pipeline.py

Re-evaluate without retraining (uses the saved checkpoint):
    python pipeline.py --no-split --no-train

Rebuild the summary from existing per-case results (no model, no GPU):
    python pipeline.py --summary-only

All artifacts are written to config.OUTPUT_DIR (./output next to this package).
"""
import argparse

import config
import make_splits
import train as train_stage
import evaluate as eval_stage


def summary_only():
    import pandas as pd
    from summary import write_summary
    df = pd.read_csv(config.RESULTS_CSV)
    print(write_summary(df, config.SUMMARY_TXT))
    print(f"Saved to {config.SUMMARY_TXT}")


def run(do_split=True, do_train=True, do_eval=True):
    if do_split:
        print("\n=== [1/3] Building splits ===")
        make_splits.main()
    if do_train:
        print("\n=== [2/3] Training ===")
        train_stage.main()
    if do_eval:
        print("\n=== [3/3] Evaluating ===")
        eval_stage.main()
    print(f"\nPipeline complete. Outputs in {config.OUTPUT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="BUSI segmentation pipeline")
    ap.add_argument("--no-split", action="store_true", help="skip building the split")
    ap.add_argument("--no-train", action="store_true", help="skip training (reuse saved checkpoint)")
    ap.add_argument("--no-eval", action="store_true", help="skip evaluation")
    ap.add_argument("--summary-only", action="store_true", help="rebuild summary from existing CSV, no model")
    args = ap.parse_args()

    if args.summary_only:
        summary_only()
    else:
        run(do_split=not args.no_split, do_train=not args.no_train, do_eval=not args.no_eval)

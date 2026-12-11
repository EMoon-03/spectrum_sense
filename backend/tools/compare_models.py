#!/usr/bin/env python3
"""Compare classifiers for the seven-class extended model (modulations.py).

Every estimator is trained on the same synthetic training captures and scored
on the same held-out captures (split by capture) and the same probe signals,
for several seeds. The results go to model_comparison.md in --output-dir.

Examples:
  python tools/compare_models.py
  python tools/compare_models.py --seeds 1 2 3 --output-dir my_results
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path
import platform
import sys

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS.parent) not in sys.path:
    sys.path.insert(0, str(TOOLS.parent))

import sklearn  # noqa: E402

import modulations as m  # noqa: E402


def _pct(value: float) -> str:
    return "n/a" if np.isnan(value) else f"{value:.1%}"


def report(seeds: list[int], captures_per_class: int, probe_captures: int) -> str:
    runs = {name: [] for name in m.ESTIMATORS}
    detail = None
    for seed in seeds:
        reports = m.evaluate_extended(
            seed=seed, captures_per_class=captures_per_class, probe_captures=probe_captures
        )
        for item in reports:
            runs[item.estimator].append(item)
        if detail is None:
            detail = {item.estimator: item for item in reports}

    lines = [
        "# Extended model: which classifier?",
        "",
        f"Seven classes ({', '.join(m.EXTENDED_CLASSES)}), {len(m.EXTENDED_FEATURE_NAMES)} features, "
        f"{captures_per_class} synthetic captures per class of 4 windows each; a quarter of the "
        "captures held out (split by capture). Probes are never trained on. "
        f"Seeds: {', '.join(map(str, seeds))}. Mean ± standard deviation across seeds.",
        "",
        "| Classifier | Top-class accuracy | Answered \"uncertain\" | Accuracy when answered | "
        "2-FSK flagged at 10 dB | OFDM flagged at 10 dB | Tone flagged at 10 dB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, items in runs.items():
        def stat(values):
            values = np.array(values, dtype=float)
            return f"{values.mean():.1%} ± {values.std():.1%}"
        flags = lambda kind: stat([i.probe_flag_rates[10.0][kind] for i in items])  # noqa: E731
        lines.append(
            f"| {name} | {stat([i.top_class_accuracy for i in items])} | "
            f"{stat([i.false_reject_rate for i in items])} | {stat([i.accepted_accuracy for i in items])} | "
            f"{flags('2-FSK')} | {flags('OFDM')} | {flags('tone')} |"
        )

    first = seeds[0]
    lines += ["", f"## By true class (top-class accuracy, seed {first})", "",
              "| Class | " + " | ".join(detail) + " |", "| --- |" + " ---: |" * len(detail)]
    for cls in m.EXTENDED_CLASSES:
        lines.append(f"| {cls} | " + " | ".join(_pct(r.accuracy_by_class[cls]) for r in detail.values()) + " |")

    lines += ["", f"## By SNR (signal windows, top-class accuracy, seed {first})", "",
              "| SNR | " + " | ".join(detail) + " |", "| --- |" + " ---: |" * len(detail)]
    for band in next(iter(detail.values())).accuracy_by_snr:
        lines.append(f"| {band} | " + " | ".join(_pct(r.accuracy_by_snr[band]) for r in detail.values()) + " |")

    chosen = detail["logistic"]
    lines += ["", f"## Confusion matrix, logistic regression (seed {first})", "",
              "Rows are the true class, columns the top-scoring class.", "",
              "| | " + " | ".join(m.EXTENDED_CLASSES) + " |", "| --- |" + " ---: |" * len(m.EXTENDED_CLASSES)]
    for cls, row in zip(m.EXTENDED_CLASSES, chosen.confusion):
        lines.append(f"| **{cls}** | " + " | ".join(str(v) for v in row) + " |")

    lines += [
        "",
        f"Generated {datetime.date.today().isoformat()} with Python {platform.python_version()}, "
        f"NumPy {np.__version__}, scikit-learn {sklearn.__version__}.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--captures-per-class", type=int, default=120)
    parser.add_argument("--probe-captures", type=int, default=25)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    text = report(args.seeds, args.captures_per_class, args.probe_captures)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "model_comparison.md"
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

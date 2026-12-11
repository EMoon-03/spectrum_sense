#!/usr/bin/env python3
"""Add a labeled real recording to the training set and measure what it changes.

Labels come from the recording's SigMF annotations, or, with --detect, from
loud stretches found by signal power. --label maps an annotation label to a
class (for the Intelsat recording, packet=QPSK); everything clear of every span
is noise. The recording is split in time (every fourth of eight blocks held
out), and the synthetic-only and synthetic + real models are scored on the same
held-out real windows and the same held-out synthetic captures. The report goes
to real_training.md in --output-dir. See real_training.py for the details.

Examples:
  python tools/train_real.py examples/intelsat37e_qpsk_excerpt.sigmf --label packet=QPSK --symbol-rate 125
  python tools/train_real.py real_iq/intelsat.sigmf-meta real_iq/intelsat.sigmf-data \\
      --detect --label packet=QPSK --symbol-rate 125 --skip-start 256
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
if str(TOOLS.parent) not in sys.path:
    sys.path.insert(0, str(TOOLS.parent))

from iq_formats import load_uploads  # noqa: E402
from prepare import PrepareSettings, prepare_recording  # noqa: E402
import real_training  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--label", action="append", default=[], metavar="NAME=CLASS",
                        help="map an annotation label to a class, e.g. packet=QPSK (repeatable)")
    parser.add_argument("--detect", action="store_true", help="find spans from signal power instead of annotations")
    parser.add_argument("--symbol-rate", type=float, default=0.0, help="resample to 8 samples per symbol first")
    parser.add_argument("--skip-start", type=int, default=0,
                        help="leave out this many samples at the start of each span (a preamble), at the recorded rate")
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    label_map = {}
    for item in args.label:
        name, _, cls = item.partition("=")
        if not cls:
            parser.error(f"--label needs NAME=CLASS, got {item!r}")
        label_map[name] = cls
    if not label_map:
        parser.error("Give at least one --label, for example --label packet=QPSK.")

    files = [(path.name, path.read_bytes()) for path in args.files]
    try:
        recording = load_uploads(files)
    except ValueError as exc:
        print(f"Could not read the recording: {exc}", file=sys.stderr)
        return 2
    spans = (real_training.detect_spans(recording.samples, next(iter(label_map)))
             if args.detect else real_training.read_sigmf_annotations(files))
    if not spans:
        print("No labeled spans: the file has no SigMF annotations. Try --detect.", file=sys.stderr)
        return 2
    samples, ratio, steps = recording.samples, (1, 1), ""
    if args.symbol_rate:
        prepared = prepare_recording(recording, PrepareSettings(symbol_rate=args.symbol_rate), limit_samples=False)
        samples, ratio, steps = prepared.recording.samples, prepared.ratio, prepared.description
    try:
        result = real_training.train_with_real(samples, spans, label_map, ratio=ratio, skip_start=args.skip_start,
                                               seed=args.seed, blocks=args.blocks)
    except ValueError as exc:
        print(f"Could not train: {exc}", file=sys.stderr)
        return 2
    text = real_training.report(result, args.files[-1].name, steps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "real_training.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

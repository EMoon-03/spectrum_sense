#!/usr/bin/env python3
"""Scan a whole SDR recording and report what was on the air, and when.

Reads any format the app reads (SigMF archive or .sigmf-meta + .sigmf-data
pair, raw cf32/ci16/ci8/cu8, .npy, .wav, or I,Q CSV), classifies every window
with the demo model (noise, BPSK, QPSK) or the extended model (also 8PSK,
16-QAM, AM, FM), and writes:

  NAME.scan.md   a summary, a one-line timeline, and a table of segments
  NAME.scan.csv  one row per window: time, level above the noise floor, answer

Windows the model does not recognize are answered "uncertain", with the reason.
The models are trained on simulated signals with rectangular pulses at 8
samples per symbol; real recordings usually need resampling first (see the
README's "Get real radio data"), and an answer on them is evidence, not proof.

Examples:
  python tools/scan_recording.py examples/intelsat37e_qpsk_excerpt.sigmf
  python tools/scan_recording.py capture.sigmf-meta capture.sigmf-data --model extended
  python tools/scan_recording.py capture.cf32 --sample-rate 2e6 --hop 512 --output-dir scans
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
import scan  # noqa: E402
from spectrum_sense import extract_features  # noqa: E402


def load_model(kind: str):
    """(model, feature function) for 'demo' or 'extended'."""
    if kind == "demo":
        from spectrum_sense import build_demo_model
        return build_demo_model().model, extract_features
    import modulations
    return modulations.build_extended_model(), modulations.extract_extended_features


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path, help="one recording, or a .sigmf-meta and .sigmf-data pair")
    parser.add_argument("--model", choices=("demo", "extended"), default="extended")
    parser.add_argument("--hop", type=int, default=None, help="samples between window starts (default 1024, no overlap)")
    parser.add_argument("--sample-rate", type=float, default=None, help="samples per second, if the file does not say")
    parser.add_argument("--symbol-rate", type=float, default=0.0,
                        help="symbols per second; resample to the model's 8 samples per symbol first (needs a sample rate)")
    parser.add_argument("--offset", type=float, default=0.0, help="move this frequency to 0 first (Hz, or cycles per sample)")
    parser.add_argument("--bandwidth", type=float, default=0.0, help="keep only this band around 0 first")
    parser.add_argument("--output-dir", type=Path, default=Path("scans"))
    args = parser.parse_args(argv)

    if len(args.files) > 2:
        parser.error("Give one recording, or a .sigmf-meta and .sigmf-data pair.")
    try:
        recording = load_uploads([(path.name, path.read_bytes()) for path in args.files])
    except (OSError, ValueError) as exc:
        print(f"Could not read the recording: {exc}", file=sys.stderr)
        return 2
    if args.sample_rate:
        recording = type(recording)(recording.samples, args.sample_rate, recording.center_frequency,
                                    recording.source_format)
    steps = ""
    if args.symbol_rate or args.offset or args.bandwidth:
        try:
            prepared = prepare_recording(
                recording,
                PrepareSettings(offset=args.offset, bandwidth=args.bandwidth, symbol_rate=args.symbol_rate),
                limit_samples=False,
            )
        except ValueError as exc:
            print(f"Could not prepare the recording: {exc}", file=sys.stderr)
            return 2
        recording, steps = prepared.recording, prepared.description
        print(steps)
    model, features = load_model(args.model)
    rate = recording.sample_rate
    try:
        result = scan.scan_samples(recording.samples, model, features, sample_rate=rate, hop=args.hop)
    except ValueError as exc:
        print(f"Could not scan the recording: {exc}", file=sys.stderr)
        return 2

    name = args.files[-1].name.split(".")[0] or "recording"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = scan.markdown_report(result, f"{args.files[-1].name} ({recording.source_format}, {args.model} model)")
    if steps:
        report = report.replace("\n\n", f"\n\nPrepared first: {steps}\n\n", 1)
    (args.output_dir / f"{name}.scan.md").write_text(report, encoding="utf-8")
    (args.output_dir / f"{name}.scan.csv").write_text(scan.windows_csv(result), encoding="utf-8")

    counts = result.counts
    print(f"{len(result.windows):,} windows, {result.occupancy:.0%} occupied, {len(result.segments):,} segments")
    print(scan.strip(result))
    print(", ".join(f"{label} {count:,}" for label, count in counts.most_common()))
    print(f"Wrote {args.output_dir / (name + '.scan.md')} and {args.output_dir / (name + '.scan.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

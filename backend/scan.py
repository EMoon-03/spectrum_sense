"""Scan a whole recording: what was on the air, when, and how loud.

scan_samples() cuts a recording into windows (optionally overlapping),
measures each window's power against the recording's noise floor, classifies
it with either the demo model (3 classes) or the extended model (7 classes),
and merges neighbouring windows with the same answer into segments. The result
is a timeline a person can read: "0.0 to 2.1 s quiet, 2.1 to 4.6 s QPSK, ...".

The noise floor is estimated from the recording itself, as the 10th
percentile of window powers, so a window's level is relative, not calibrated
in dBm. A recording that is occupied all the time has no quiet windows and
its floor reads high; the report says how the floor was found.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import csv
from dataclasses import dataclass
from io import StringIO

import numpy as np

from signal_config import NOT_CLASSIFIABLE, SAMPLES_PER_WINDOW, UNCERTAIN
from spectrum_sense import SignalClassifier, classify_features

FLOOR_PERCENTILE = 10.0
# A window this far above the floor is counted as occupied.
OCCUPIED_DB = 3.0


@dataclass(frozen=True)
class WindowResult:
    start: int  # first sample
    level_db: float  # power relative to the noise floor
    occupied: bool
    label: str  # a class, "uncertain", or "not classifiable"
    reason: str
    top_score: float  # NaN when not classifiable


@dataclass(frozen=True)
class Segment:
    label: str
    first_window: int
    windows: int
    start: int  # first sample
    stop: int  # one past the last sample
    mean_level_db: float


@dataclass(frozen=True, eq=False)
class ScanResult:
    classes: tuple[str, ...]
    window_size: int
    hop: int
    sample_rate: float | None
    floor_db: float  # absolute power of the floor, dB re unit power
    windows: tuple[WindowResult, ...]
    segments: tuple[Segment, ...]
    ignored_samples: int

    def seconds(self, sample: int) -> float | None:
        return None if not self.sample_rate else sample / self.sample_rate

    @property
    def counts(self) -> Counter:
        return Counter(w.label for w in self.windows)

    @property
    def occupancy(self) -> float:
        return float(np.mean([w.occupied for w in self.windows]))


def scan_samples(
    samples: np.ndarray,
    model: SignalClassifier,
    features: Callable[[np.ndarray], np.ndarray],
    *,
    sample_rate: float | None = None,
    window_size: int = SAMPLES_PER_WINDOW,
    hop: int | None = None,
) -> ScanResult:
    """Classify every complete window of `samples` (step `hop`, default no
    overlap) with `model`, whose features come from `features`."""
    samples = np.asarray(samples, dtype=np.complex128)
    if samples.ndim != 1:
        raise ValueError("Provide a one-dimensional array of I/Q samples.")
    hop = window_size if hop is None else int(hop)
    if not 0 < hop <= window_size:
        raise ValueError(f"The hop must be between 1 and {window_size} samples.")
    if len(samples) < window_size:
        raise ValueError(f"The recording needs at least {window_size:,} samples.")
    starts = np.arange(0, len(samples) - window_size + 1, hop)
    powers = np.array([np.mean(np.abs(samples[s : s + window_size]) ** 2) for s in starts])
    with np.errstate(divide="ignore"):
        power_db = 10 * np.log10(powers)
    finite = power_db[np.isfinite(power_db)]
    floor_db = float(np.percentile(finite, FLOOR_PERCENTILE)) if len(finite) else float("nan")
    levels = power_db - floor_db

    rows, valid, reasons = [], [], [""] * len(starts)
    for index, start in enumerate(starts):
        try:
            rows.append(features(samples[start : start + window_size]))
            valid.append(index)
        except ValueError as exc:
            reasons[index] = str(exc)
    labels = [NOT_CLASSIFIABLE] * len(starts)
    tops = np.full(len(starts), np.nan)
    if rows:
        scores, decisions = classify_features(model, np.vstack(rows))
        for index, decision, row in zip(valid, decisions, scores):
            labels[index] = decision.label
            reasons[index] = decision.reason or ""
            tops[index] = float(np.max(row))

    results = tuple(
        WindowResult(
            int(s), float(level), bool(np.isfinite(level) and level >= OCCUPIED_DB),
            label, reason, float(top),
        )
        for s, level, label, reason, top in zip(starts, levels, labels, reasons, tops)
    )
    return ScanResult(
        classes=model.classes,
        window_size=window_size,
        hop=hop,
        sample_rate=sample_rate,
        floor_db=floor_db,
        windows=results,
        segments=_segments(results, window_size),
        ignored_samples=int(len(samples) - (starts[-1] + window_size)),
    )


def _segments(windows: tuple[WindowResult, ...], window_size: int) -> tuple[Segment, ...]:
    segments, begin = [], 0
    for index in range(1, len(windows) + 1):
        if index == len(windows) or windows[index].label != windows[begin].label:
            chunk = windows[begin:index]
            levels = [w.level_db for w in chunk if np.isfinite(w.level_db)]
            segments.append(
                Segment(
                    label=chunk[0].label,
                    first_window=begin,
                    windows=len(chunk),
                    start=chunk[0].start,
                    stop=chunk[-1].start + window_size,
                    mean_level_db=float(np.mean(levels)) if levels else float("nan"),
                )
            )
            begin = index
    return tuple(segments)


# One character per class for the terminal strip.
SYMBOLS = {"noise": ".", "BPSK": "B", "QPSK": "Q", "8PSK": "8", "16-QAM": "M", "AM": "A",
           "FM": "F", UNCERTAIN: "?", NOT_CLASSIFIABLE: "x"}


def strip(result: ScanResult, width: int = 72) -> str:
    """A one-line picture of the timeline: each character is the most common
    answer in its share of the windows."""
    labels = [w.label for w in result.windows]
    if len(labels) <= width:
        return "".join(SYMBOLS.get(label, "?") for label in labels)
    edges = np.linspace(0, len(labels), width + 1).astype(int)
    return "".join(
        SYMBOLS.get(Counter(labels[a:b]).most_common(1)[0][0], "?") for a, b in zip(edges[:-1], edges[1:])
    )


def _db(value: float) -> str:
    """A signed level with no '-0.0'."""
    if not np.isfinite(value):
        return "n/a"
    value = round(value, 1)
    return f"{value + 0.0:+.1f} dB"


ORDER = ("noise", "BPSK", "QPSK", "8PSK", "16-QAM", "AM", "FM")


def _ordered(classes) -> list[str]:
    return sorted(classes, key=lambda c: (ORDER.index(c) if c in ORDER else len(ORDER), c))


def _where(result: ScanResult, sample: int) -> str:
    seconds = result.seconds(sample)
    return f"{seconds:.3f} s" if seconds is not None else f"sample {sample:,}"


def markdown_report(result: ScanResult, title: str, *, max_segments: int = 60) -> str:
    total = len(result.windows)
    counts = result.counts
    lines = [
        f"# Scan: {title}",
        "",
        f"{total:,} windows of {result.window_size:,} samples"
        + (f", every {result.hop:,} samples" if result.hop != result.window_size else "")
        + (f", at {result.sample_rate:,.0f} samples per second" if result.sample_rate else "")
        + f". Model classes: {', '.join(_ordered(result.classes))}.",
        "",
        f"Noise floor: the {FLOOR_PERCENTILE:g}th percentile of window powers, {round(result.floor_db, 1) + 0.0:.1f} dB "
        f"(relative to unit power; not calibrated). A window {OCCUPIED_DB:g} dB or more above it counts "
        f"as occupied: **{result.occupancy:.0%}** of windows.",
        "",
        "```",
        strip(result),
        "```",
        "",
        "Legend: " + ", ".join(f"`{s}` {k}" for k, s in SYMBOLS.items()),
        "",
        "## Answers",
        "",
        "| Answer | Windows | Share |",
        "| --- | ---: | ---: |",
    ]
    for label, count in counts.most_common():
        lines.append(f"| {label} | {count:,} | {count / total:.0%} |")
    lines += ["", "## Timeline", "", "| From | To | Answer | Windows | Level above floor |",
              "| --- | --- | --- | ---: | ---: |"]
    for segment in result.segments[:max_segments]:
        lines.append(
            f"| {_where(result, segment.start)} | {_where(result, segment.stop)} | {segment.label} | "
            f"{segment.windows:,} | {_db(segment.mean_level_db)} |"
        )
    if len(result.segments) > max_segments:
        lines.append(f"| … | | {len(result.segments) - max_segments:,} more segments in the CSV | | |")
    reasons = Counter(w.reason for w in result.windows if w.label == UNCERTAIN)
    if reasons:
        lines += ["", "Why windows were uncertain: "
                  + "; ".join(f"{reason} ({count:,})" for reason, count in reasons.most_common()) + "."]
    if result.ignored_samples:
        lines += ["", f"{result.ignored_samples:,} samples after the last complete window were not scanned."]
    return "\n".join(lines) + "\n"


def windows_csv(result: ScanResult) -> str:
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["window", "start_sample", "start_seconds", "level_db_above_floor", "occupied",
                     "answer", "reason", "top_score"])
    for index, w in enumerate(result.windows):
        seconds = result.seconds(w.start)
        writer.writerow([
            index, w.start, "" if seconds is None else f"{seconds:.6f}",
            f"{w.level_db:.2f}" if np.isfinite(w.level_db) else "", int(w.occupied),
            w.label, w.reason, "" if np.isnan(w.top_score) else f"{w.top_score:.4f}",
        ])
    return out.getvalue()

"""Teach the model a real recording: labeled windows, a split in time, and a
before/after measurement.

The demo model has seen only simulated signals, and on real recordings it
mostly answers "uncertain" (see the README's "What to expect from the model").
This module adds labeled windows of a real recording to the synthetic training
set and measures, on a part of the recording the model never trained on,
whether that helps:

1. Labels. Each window is labeled from SigMF annotations (core:sample_start,
   core:sample_count, core:label), or, for a recording without them, from loud
   stretches found by signal power (make_real_example.loud_stretches). A
   window wholly inside a labeled span takes the span's class; a window clear
   of every span is noise; a window that straddles an edge is left out.
2. Split. The recording is cut into contiguous blocks of time, and every
   fourth block is held out for testing, so neighbouring windows, which look
   alike, never sit on both sides. A training window right next to a test
   block is left out too.
3. Training. The synthetic training set is the demo model's; the real training
   windows join it, each block as its own capture, so the distance limit is
   still set on captures held back from fitting.
4. Measurement. Both models, synthetic-only and synthetic plus real, answer
   the same held-out real windows and the same held-out synthetic captures.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from signal_config import SAMPLES_PER_WINDOW, UNCERTAIN
from spectrum_sense import (
    SignalClassifier,
    classify_features,
    extract_features,
    make_dataset,
    train_classifier,
    uncertain_rates,
)

TOOLS = Path(__file__).resolve().parent / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import make_real_example  # noqa: E402

# Windows this close to a span's edge are left out, as in tools/evaluate_real.py.
EDGE_MARGIN = make_real_example.SMOOTHING // 2


@dataclass(frozen=True)
class Span:
    start: int  # first sample, at the recording's own rate
    stop: int  # one past the last sample
    label: str


def read_sigmf_annotations(files: Sequence[tuple[str, bytes]]) -> list[Span]:
    """Spans from a .sigmf archive or a .sigmf-meta file (a .sigmf-data file is ignored)."""
    meta = None
    for name, data in files:
        suffix = PurePosixPath(name).suffix.lower()
        if suffix == ".sigmf-meta":
            meta = json.loads(data)
        elif suffix == ".sigmf":
            import io
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                member = next(m for m in archive.getmembers() if m.name.endswith(".sigmf-meta"))
                meta = json.load(archive.extractfile(member))
    if meta is None:
        return []
    spans = []
    for note in meta.get("annotations", []):
        start, count = note.get("core:sample_start"), note.get("core:sample_count")
        if isinstance(start, int) and isinstance(count, int) and count > 0:
            spans.append(Span(start, start + count, str(note.get("core:label", "signal"))))
    return sorted(spans, key=lambda span: span.start)


def detect_spans(samples: np.ndarray, label: str = "packet",
                 min_length: int = make_real_example.MIN_PACKET_SAMPLES) -> list[Span]:
    """Loud stretches of at least min_length samples, labeled `label`."""
    return [Span(start, stop, label) for start, stop in make_real_example.loud_stretches(samples)
            if stop - start >= min_length]


def label_windows(
    spans: Sequence[Span],
    count: int,
    label_map: dict[str, str],
    *,
    ratio: tuple[int, int] = (1, 1),
    window_size: int = SAMPLES_PER_WINDOW,
    skip_start: int = 0,
    margin: int = EDGE_MARGIN,
) -> list[str | None]:
    """A class, "noise", or None (left out) for each of `count` windows of a
    recording resampled by ratio = (up, down). Spans are at the original rate;
    skip_start leaves out the first samples of each span (a preamble)."""
    up, down = ratio
    labels: list[str | None] = []
    for index in range(count):
        first = index * window_size * down / up
        end = (index + 1) * window_size * down / up
        inside = [
            span for span in spans
            if span.start + skip_start + margin <= first and end <= span.stop - margin
        ]
        if inside:
            labels.append(label_map.get(inside[0].label))
        elif all(end <= span.start - margin or span.stop + margin <= first for span in spans):
            labels.append("noise")
        else:
            labels.append(None)
    return labels


def block_split(count: int, blocks: int = 8, test_every: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(block of each window, train window indices, test window indices).

    Windows are cut into `blocks` contiguous runs; blocks test_every - 1,
    2 * test_every - 1, ... are the test set.
    """
    if count < blocks:
        raise ValueError(f"The recording needs at least {blocks} windows to split into {blocks} blocks.")
    block = np.minimum(np.arange(count) * blocks // count, blocks - 1)
    test = (block % test_every) == test_every - 1
    return block, np.flatnonzero(~test), np.flatnonzero(test)


@dataclass(frozen=True)
class Scores:
    windows: int
    top_class_accuracy: float
    answered: float  # share not "uncertain"
    accuracy_when_answered: float  # NaN if none answered
    by_class: dict[str, tuple[int, float, float]]  # class -> (windows, answered, accuracy when answered)


def score(model: SignalClassifier, features: np.ndarray, truth: np.ndarray) -> Scores:
    scores, decisions = classify_features(model, features)
    top = np.asarray(model.classes)[np.argmax(scores, axis=1)]
    rejected, accepted = uncertain_rates(decisions, truth)
    by_class = {}
    for name in sorted(set(truth)):
        mask = truth == name
        chosen = [d for d, keep in zip(decisions, mask) if keep]
        r, a = uncertain_rates(chosen, truth[mask])
        by_class[name] = (int(mask.sum()), 1 - r, a)
    return Scores(len(truth), float(np.mean(top == truth)), 1 - rejected, accepted, by_class)


@dataclass(frozen=True, eq=False)
class RealTrainingResult:
    windows: int
    labeled: dict[str, int]  # class -> labeled windows (train + test)
    left_out: int
    train_windows: int
    test_windows: int
    real_before: Scores  # synthetic-only model on the held-out real windows
    real_after: Scores  # synthetic + real model on the same windows
    synthetic_before: Scores  # both models on the same held-out synthetic captures
    synthetic_after: Scores
    model_after: SignalClassifier


def train_with_real(
    samples: np.ndarray,
    spans: Sequence[Span],
    label_map: dict[str, str],
    *,
    ratio: tuple[int, int] = (1, 1),
    skip_start: int = 0,
    seed: int = 42,
    captures_per_class: int = 100,
    windows_per_capture: int = 4,
    blocks: int = 8,
    features: Callable[[np.ndarray], np.ndarray] = extract_features,
) -> RealTrainingResult:
    """Label, split, train both models, and score them (see the module docstring).
    `samples` are already prepared (resampled by `ratio`)."""
    count = len(samples) // SAMPLES_PER_WINDOW
    labels = label_windows(spans, count, label_map, ratio=ratio, skip_start=skip_start)
    block, train_idx, test_idx = block_split(count, blocks)
    # Windows labeled None are left out, and so is a training window that
    # touches a test window, since neighbours look alike.
    keep = np.array([lab is not None for lab in labels])
    is_test = np.zeros(count, bool)
    is_test[test_idx] = True
    touching = np.zeros(count, bool)
    touching[1:] |= is_test[:-1]
    touching[:-1] |= is_test[1:]
    train_idx = train_idx[keep[train_idx] & ~touching[train_idx]]
    test_idx = test_idx[keep[test_idx]]
    rows = np.vstack([features(samples[i * SAMPLES_PER_WINDOW:(i + 1) * SAMPLES_PER_WINDOW]) for i in range(count)])
    truth = np.array([lab if lab is not None else "" for lab in labels])
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("No labeled windows on one side of the split; the recording is too short.")

    rng = np.random.default_rng(seed)
    synth_windows, synth_labels, synth_groups, _, _ = make_dataset(rng, captures_per_class, windows_per_capture)
    synth_rows = np.vstack([features(w) for w in synth_windows])
    s_train, s_test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(synth_rows, synth_labels, synth_groups)
    )
    before, _, _ = train_classifier(synth_rows[s_train], synth_labels[s_train], synth_groups[s_train], seed=seed)
    real_groups = synth_groups.max() + 1 + block[train_idx]
    after, _, _ = train_classifier(
        np.vstack([synth_rows[s_train], rows[train_idx]]),
        np.concatenate([synth_labels[s_train], truth[train_idx]]),
        np.concatenate([synth_groups[s_train], real_groups]),
        seed=seed,
    )
    labeled = {}
    for name in sorted({lab for lab in labels if lab is not None}):
        labeled[name] = int(sum(lab == name for lab in labels))
    return RealTrainingResult(
        windows=count,
        labeled=labeled,
        left_out=int(sum(lab is None for lab in labels)),
        train_windows=len(train_idx),
        test_windows=len(test_idx),
        real_before=score(before, rows[test_idx], truth[test_idx]),
        real_after=score(after, rows[test_idx], truth[test_idx]),
        synthetic_before=score(before, synth_rows[s_test], synth_labels[s_test]),
        synthetic_after=score(after, synth_rows[s_test], synth_labels[s_test]),
        model_after=after,
    )


def _pct(value: float) -> str:
    return "n/a" if value != value else f"{value:.1%}"


def report(result: RealTrainingResult, title: str, steps: str = "") -> str:
    lines = [
        f"# Training on a real recording: {title}",
        "",
        (f"Prepared first: {steps}" if steps else "Used as recorded."),
        "",
        f"{result.windows:,} windows of {SAMPLES_PER_WINDOW:,} samples. Labeled: "
        + ", ".join(f"{n:,} {name}" for name, n in result.labeled.items())
        + f"; {result.left_out:,} straddle a span edge and are left out. Split in time: "
        f"{result.train_windows:,} training and {result.test_windows:,} held-out test windows "
        "(every fourth of eight contiguous blocks).",
        "",
        "| Model | Test set | Top-class accuracy | Answered | Accuracy when answered |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, real, synth in (("Synthetic only", result.real_before, result.synthetic_before),
                              ("Synthetic + real", result.real_after, result.synthetic_after)):
        lines.append(f"| {name} | real, held out | {_pct(real.top_class_accuracy)} | {_pct(real.answered)} | "
                     f"{_pct(real.accuracy_when_answered)} |")
        lines.append(f"| {name} | synthetic, held out | {_pct(synth.top_class_accuracy)} | {_pct(synth.answered)} | "
                     f"{_pct(synth.accuracy_when_answered)} |")
    lines += ["", "By true class on the held-out real windows (answered, accuracy when answered):", "",
              "| Class | Windows | Synthetic only | Synthetic + real |", "| --- | ---: | --- | --- |"]
    for name, (n, answered, accuracy) in result.real_before.by_class.items():
        n2, answered2, accuracy2 = result.real_after.by_class[name]
        lines.append(f"| {name} | {n:,} | {_pct(answered)} answered, {_pct(accuracy)} right | "
                     f"{_pct(answered2)} answered, {_pct(accuracy2)} right |")
    return "\n".join(lines) + "\n"


__all__ = [
    "Span", "read_sigmf_annotations", "detect_spans", "label_windows", "block_split",
    "train_with_real", "report", "UNCERTAIN",
]

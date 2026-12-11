"""An extended model: seven signal types instead of three.

The app's demo model (spectrum_sense.build_demo_model) knows noise, BPSK, and
QPSK, and uses 8PSK and 16-QAM only as probes. This module trains a second
model on seven classes, noise, BPSK, QPSK, 8PSK, 16-QAM, AM, and FM, with the
same "uncertain" checks: a window far from every trained class, or with a low
top score, is answered "uncertain". Three new probes it never trains on test
those checks: an unmodulated tone, 2-FSK, and an OFDM-like multicarrier signal.

Everything here reuses the demo model's building blocks: the transmitter
(_transmit), the shift-invariant line measurement (line_strength), the eight
demo features, the class fits behind the distance check, and the decision
rule. The extended features add four columns the new classes need. The
classifier can be the demo's logistic regression or a gradient-boosted tree
ensemble; tools/compare_models.py measures both on the same held-out captures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from signal_config import (
    CALIBRATION_FRACTION,
    DISTANCE_PERCENTILE,
    FEATURES,
    FREQ_OFFSET_RANGE,
    SAMPLES_PER_SYMBOL,
    SAMPLES_PER_WINDOW,
    SNR_DB_RANGE,
    UNCERTAIN,
)
from spectrum_sense import (
    SignalClassifier,
    _transmit,
    classify_features,
    complex_gaussian,
    extract_features,
    fit_novelty,
    line_strength,
    novelty_distance,
    uncertain_rates,
)

EXTENDED_CLASSES = ("noise", "BPSK", "QPSK", "8PSK", "16-QAM", "AM", "FM")
# Signal types the extended model never trains on; they only test "uncertain".
EXTENDED_PROBES = ("tone", "2-FSK", "OFDM")
DIGITAL = ("BPSK", "QPSK", "8PSK", "16-QAM")
ANALOG = ("AM", "FM")

# The four columns added to the eight demo features.
EXTRA_FEATURES = (
    ("carrier line", "Strength of the spectral line in the signal itself; strong for AM and a bare tone."),
    ("eighth-power line", "Strength of the spectral line in the eighth power of each sample's phase; strong for BPSK, QPSK, and 8PSK."),
    ("eight-phase symbol steps", "Whether the phase steps between symbols are multiples of 45 degrees, as in 8PSK."),
    ("frequency wander", "Spread of the sample-to-sample phase step; high for FM and noise, low for steady symbols."),
)
EXTENDED_FEATURE_NAMES = tuple(name for name, _ in FEATURES) + tuple(
    name for name, _ in EXTRA_FEATURES
)

# Analog message: lowpass Gaussian noise whose bandwidth is a share of the
# sample rate, so a window holds many message cycles but the signal stays narrow.
MESSAGE_BANDWIDTH = (0.004, 0.02)  # cycles per sample
AM_DEPTH = (0.3, 0.9)  # modulation index
FM_DEVIATION = (0.01, 0.05)  # peak frequency deviation, cycles per sample
FSK_DEVIATION = (0.02, 0.06)  # tone spacing / 2, cycles per sample
OFDM_SUBCARRIERS = 32


def _message(rng: np.random.Generator, n: int) -> np.ndarray:
    """Unit-peak lowpass noise: a stand-in for speech or music."""
    bandwidth = float(rng.uniform(*MESSAGE_BANDWIDTH))
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum[np.fft.rfftfreq(n) > bandwidth] = 0
    message = np.fft.irfft(spectrum, n)
    return message / max(float(np.max(np.abs(message))), 1e-12)


def _impair(signal: np.ndarray, rng: np.random.Generator, offset: float, snr_db: float) -> np.ndarray:
    """Unit signal power, a random carrier phase, the offset, and noise at snr_db."""
    n = len(signal)
    signal = signal / np.sqrt(np.mean(np.abs(signal) ** 2))
    phase = float(rng.uniform(0, 2 * np.pi))
    signal = signal * np.exp(1j * (phase + 2 * np.pi * offset * np.arange(n)))
    return signal + complex_gaussian(rng, n) * 10 ** (-snr_db / 20)


def _symbols(kind: str, rng: np.random.Generator, count: int) -> np.ndarray:
    if kind == "BPSK":
        return rng.choice((-1.0, 1.0), size=count).astype(complex)
    if kind == "QPSK":
        return (rng.choice((-1.0, 1.0), count) + 1j * rng.choice((-1.0, 1.0), count)) / np.sqrt(2)
    if kind == "8PSK":
        return np.exp(2j * np.pi * rng.integers(0, 8, size=count) / 8)
    if kind == "16-QAM":
        levels = np.array((-3.0, -1.0, 1.0, 3.0))
        return (rng.choice(levels, count) + 1j * rng.choice(levels, count)) / np.sqrt(10)
    raise ValueError(f"Not a digital class: {kind}")


def synthesize(
    kind: str,
    rng: np.random.Generator,
    windows: int,
    *,
    snr_db: float | None = None,
    offset: float | None = None,
) -> tuple[np.ndarray, float | None, float]:
    """One continuous capture of `kind` (a class or a probe), cut into windows.

    Returns (windows, SNR in dB or None for noise, carrier offset). Digital
    classes use the demo model's transmitter (rectangular pulses at 8 samples
    per symbol). Power is normalized so it cannot reveal the label.
    """
    n = windows * SAMPLES_PER_WINDOW
    offset = float(rng.uniform(*FREQ_OFFSET_RANGE) if offset is None else offset)
    if kind == "noise":
        samples, snr = complex_gaussian(rng, n), None
    else:
        snr = float(rng.uniform(*SNR_DB_RANGE) if snr_db is None else snr_db)
        if kind in DIGITAL:
            samples = _transmit(_symbols(kind, rng, n // SAMPLES_PER_SYMBOL + 2), rng, n, offset, snr)
        elif kind == "AM":
            depth = float(rng.uniform(*AM_DEPTH))
            samples = _impair(1.0 + depth * _message(rng, n), rng, offset, snr)
        elif kind == "FM":
            deviation = float(rng.uniform(*FM_DEVIATION))
            phase = 2 * np.pi * deviation * np.cumsum(_message(rng, n))
            samples = _impair(np.exp(1j * phase), rng, offset, snr)
        elif kind == "tone":
            samples = _transmit(np.ones(n // SAMPLES_PER_SYMBOL + 2, complex), rng, n, offset, snr)
        elif kind == "2-FSK":
            deviation = float(rng.uniform(*FSK_DEVIATION))
            bits = np.repeat(rng.choice((-1.0, 1.0), n // SAMPLES_PER_SYMBOL + 2), SAMPLES_PER_SYMBOL)[:n]
            # Continuous phase, so the only change at a symbol edge is the frequency.
            samples = _impair(np.exp(2j * np.pi * deviation * np.cumsum(bits)), rng, offset, snr)
        elif kind == "OFDM":
            symbol = 2 * OFDM_SUBCARRIERS  # half the bins used, so the signal is not full-band
            count = n // symbol + 1
            grid = np.zeros((count, symbol), complex)
            grid[:, 1 : OFDM_SUBCARRIERS + 1] = _symbols("QPSK", rng, count * OFDM_SUBCARRIERS).reshape(
                count, OFDM_SUBCARRIERS
            )
            samples = _impair(np.fft.ifft(grid, axis=1).ravel()[:n], rng, offset, snr)
        else:
            raise ValueError(f"Unknown signal type: {kind}")
    samples = samples / np.sqrt(np.mean(np.abs(samples) ** 2))
    return samples.reshape(windows, SAMPLES_PER_WINDOW), snr, offset


def extract_extended_features(window: np.ndarray) -> np.ndarray:
    """The eight demo features, then EXTRA_FEATURES, all invariant to
    amplitude, carrier phase, and a frequency shift."""
    base = extract_features(window)  # validates the window
    window = np.asarray(window, dtype=np.complex128)
    window = window / np.sqrt(np.mean(np.abs(window) ** 2))
    steps = window[SAMPLES_PER_SYMBOL:] * np.conj(window[:-SAMPLES_PER_SYMBOL])
    steps = steps / np.maximum(np.abs(steps), 1e-12)
    lag = window[1:] * np.conj(window[:-1])
    # A frequency shift adds the same angle to every step, so the spread of
    # the steps' angles around their circular mean does not change.
    lag = lag / np.maximum(np.abs(lag), 1e-12)
    centered = lag * np.conj(np.mean(lag)) / max(float(np.abs(np.mean(lag))), 1e-12)
    extra = np.array(
        [
            line_strength(window),
            line_strength((window / np.maximum(np.abs(window), 1e-12)) ** 8),
            float(np.abs(np.mean(steps**8))),
            float(np.std(np.angle(centered))),
        ]
    )
    features = np.concatenate([base, extra])
    if not np.isfinite(features).all():
        raise ValueError("Could not compute finite features for this I/Q window.")
    return features


def make_extended_dataset(
    rng: np.random.Generator, captures_per_class: int, windows: int, classes: Sequence[str] = EXTENDED_CLASSES
):
    """Features, labels, capture ids (groups), and SNRs (NaN for noise)."""
    rows, labels, groups, snrs = [], [], [], []
    capture = 0
    for label in classes:
        for _ in range(captures_per_class):
            capture_windows, snr, _ = synthesize(label, rng, windows)
            rows.extend(extract_extended_features(window) for window in capture_windows)
            labels.extend([label] * windows)
            groups.extend([capture] * windows)
            snrs.extend([np.nan if snr is None else snr] * windows)
            capture += 1
    return np.vstack(rows), np.asarray(labels), np.asarray(groups), np.asarray(snrs, dtype=float)


ESTIMATORS = {
    "logistic": lambda seed: LogisticRegression(max_iter=2000),
    "boosted trees": lambda seed: HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed
    ),
    "random forest": lambda seed: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, n_jobs=1, random_state=seed
    ),
}


def train_extended(
    features: np.ndarray, labels: np.ndarray, groups: np.ndarray, *, seed: int, estimator: str = "logistic"
) -> SignalClassifier:
    """Like spectrum_sense.train_classifier, with any estimator in ESTIMATORS:
    fit on most training captures, set the distance limit on the rest."""
    fit_rows, calibration_rows = next(
        GroupShuffleSplit(n_splits=1, test_size=CALIBRATION_FRACTION, random_state=seed).split(
            features, labels, groups
        )
    )
    pipeline = make_pipeline(StandardScaler(), ESTIMATORS[estimator](seed))
    pipeline.fit(features[fit_rows], labels[fit_rows])
    scaler = pipeline[0]
    novelty = fit_novelty(scaler.transform(features[fit_rows]), labels[fit_rows])
    calibration = novelty_distance(novelty, scaler.transform(features[calibration_rows]))
    return SignalClassifier(pipeline, novelty, float(np.percentile(calibration, DISTANCE_PERCENTILE)))


@dataclass(frozen=True, eq=False)
class ExtendedReport:
    """One estimator's measurements on the held-out captures and the probes."""

    estimator: str
    model: SignalClassifier
    test_windows: int
    top_class_accuracy: float  # always naming the top class
    false_reject_rate: float  # known windows answered "uncertain"
    accepted_accuracy: float  # accuracy on the windows it answered
    accuracy_by_snr: dict[str, float]  # top-class accuracy of signal windows by SNR band
    accuracy_by_class: dict[str, float]  # top-class accuracy per true class
    confusion: np.ndarray  # rows true, columns predicted, in EXTENDED_CLASSES order
    probe_flag_rates: dict[float, dict[str, float]]  # SNR -> probe -> share "uncertain"


def evaluate_extended(
    estimators: Sequence[str] = tuple(ESTIMATORS),
    *,
    seed: int = 7,
    captures_per_class: int = 120,
    windows: int = 4,
    probe_snrs_db: Sequence[float] = (5.0, 10.0),
    probe_captures: int = 25,
) -> list[ExtendedReport]:
    """Train each estimator on the same captures and score the same held-out
    captures (split by capture, so no capture is on both sides) and probes."""
    rng = np.random.default_rng(seed)
    features, labels, groups, snrs = make_extended_dataset(rng, captures_per_class, windows)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(features, labels, groups))
    probe_rng = np.random.default_rng(seed + 1)
    probes = {
        float(snr): {
            kind: np.vstack(
                [
                    extract_extended_features(w)
                    for _ in range(probe_captures)
                    for w in synthesize(kind, probe_rng, windows, snr_db=snr)[0]
                ]
            )
            for kind in EXTENDED_PROBES
        }
        for snr in probe_snrs_db
    }
    edges = np.linspace(*SNR_DB_RANGE, 5)
    reports = []
    for name in estimators:
        model = train_extended(features[train], labels[train], groups[train], seed=seed, estimator=name)
        scores, decisions = classify_features(model, features[test])
        top = np.asarray(model.classes)[np.argmax(scores, axis=1)]
        truth, test_snrs = labels[test], snrs[test]
        rejected, accepted = uncertain_rates(decisions, truth)
        by_snr = {}
        for lower, upper in zip(edges[:-1], edges[1:]):
            mask = (test_snrs >= lower) & ((test_snrs < upper) | (upper == edges[-1]) & (test_snrs <= upper))
            if mask.any():
                by_snr[f"{lower:g} to {upper:g} dB"] = float(np.mean(top[mask] == truth[mask]))
        order = {name: i for i, name in enumerate(EXTENDED_CLASSES)}
        confusion = np.zeros((len(EXTENDED_CLASSES), len(EXTENDED_CLASSES)), int)
        for actual, guess in zip(truth, top):
            confusion[order[actual], order[guess]] += 1
        flags = {
            snr: {
                kind: float(np.mean([d.label == UNCERTAIN for d in classify_features(model, rows)[1]]))
                for kind, rows in by_kind.items()
            }
            for snr, by_kind in probes.items()
        }
        reports.append(
            ExtendedReport(
                estimator=name,
                model=model,
                test_windows=len(test),
                top_class_accuracy=float(np.mean(top == truth)),
                false_reject_rate=rejected,
                accepted_accuracy=accepted,
                accuracy_by_snr=by_snr,
                accuracy_by_class={c: float(np.mean(top[truth == c] == c)) for c in EXTENDED_CLASSES},
                confusion=confusion,
                probe_flag_rates=flags,
            )
        )
    return reports


def build_extended_model(seed: int = 7, captures_per_class: int = 120, windows: int = 4,
                         estimator: str = "logistic") -> SignalClassifier:
    """The extended model used by tools/scan_recording.py: trained on the same
    training captures evaluate_extended uses, without the held-out ones."""
    rng = np.random.default_rng(seed)
    features, labels, groups, _ = make_extended_dataset(rng, captures_per_class, windows)
    train, _ = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(features, labels, groups))
    return train_extended(features[train], labels[train], groups[train], seed=seed, estimator=estimator)

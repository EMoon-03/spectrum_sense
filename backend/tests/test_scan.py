"""Tests for whole-recording scans (scan.py and tools/scan_recording.py)."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

import modulations as m
import scan
from signal_config import NOT_CLASSIFIABLE, SAMPLES_PER_WINDOW, UNCERTAIN
from spectrum_sense import complex_gaussian

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "tools"))
import scan_recording  # noqa: E402

PLAN = (("noise", 3), ("BPSK", 4), ("noise", 2), ("FM", 4), ("16-QAM", 4), ("AM", 3))


def mixed_recording(seed: int = 1, snr_db: float = 12.0) -> np.ndarray:
    """Noise everywhere, with signals snr_db above it in the PLAN's slots."""
    rng = np.random.default_rng(seed)
    parts = []
    for kind, windows in PLAN:
        background = complex_gaussian(rng, windows * SAMPLES_PER_WINDOW)
        if kind != "noise":
            clean = m.synthesize(kind, rng, windows, snr_db=60.0)[0].ravel()
            background = background + clean * 10 ** (snr_db / 20)
        parts.append(background)
    return np.concatenate(parts)


class ScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.build_extended_model(seed=3, captures_per_class=60)
        cls.result = scan.scan_samples(mixed_recording(), cls.model, m.extract_extended_features,
                                       sample_rate=1e4)

    def test_segments_follow_the_recording(self):
        self.assertEqual([(s.label, s.windows) for s in self.result.segments], list(PLAN))

    def test_segments_cover_every_window_in_order(self):
        segments = self.result.segments
        self.assertEqual(sum(s.windows for s in segments), len(self.result.windows))
        for before, after in zip(segments, segments[1:]):
            self.assertEqual(before.stop, after.start)

    def test_levels_and_occupancy(self):
        for window, (kind, _) in zip(self.result.windows, [p for p in PLAN for _ in range(p[1])]):
            self.assertEqual(window.occupied, kind != "noise")
        signal_levels = [s.mean_level_db for s in self.result.segments if s.label != "noise"]
        for level in signal_levels:
            self.assertAlmostEqual(level, 10 * np.log10(1 + 10 ** 1.2), delta=0.6)
        self.assertAlmostEqual(self.result.occupancy, 15 / 20)

    def test_times_use_the_sample_rate(self):
        self.assertAlmostEqual(self.result.seconds(SAMPLES_PER_WINDOW), 0.1024)
        no_rate = scan.scan_samples(mixed_recording(), self.model, m.extract_extended_features)
        self.assertIsNone(no_rate.seconds(10))
        self.assertIn("sample 3,072", scan.markdown_report(no_rate, "x"))

    def test_overlapping_windows(self):
        result = scan.scan_samples(mixed_recording(), self.model, m.extract_extended_features, hop=512)
        self.assertEqual(len(result.windows), 2 * 20 - 1)
        self.assertEqual(result.windows[1].start, 512)

    def test_zero_windows_are_not_classifiable_and_do_not_stop_the_scan(self):
        samples = mixed_recording()
        samples[:SAMPLES_PER_WINDOW] = 0
        result = scan.scan_samples(samples, self.model, m.extract_extended_features)
        self.assertEqual(result.windows[0].label, NOT_CLASSIFIABLE)
        self.assertEqual(result.windows[1].label, "noise")
        self.assertFalse(result.windows[0].occupied)

    def test_bad_input_is_refused(self):
        with self.assertRaises(ValueError):
            scan.scan_samples(np.ones(100, complex), self.model, m.extract_extended_features)
        with self.assertRaises(ValueError):
            scan.scan_samples(mixed_recording(), self.model, m.extract_extended_features, hop=0)
        with self.assertRaises(ValueError):
            scan.scan_samples(np.ones((2, 2048), complex), self.model, m.extract_extended_features)

    def test_strip_has_one_character_per_window_or_bucket(self):
        self.assertEqual(scan.strip(self.result), "...BBBB..FFFFMMMMAAA")
        self.assertEqual(len(scan.strip(self.result, width=10)), 10)

    def test_reports(self):
        text = scan.markdown_report(self.result, "test")
        self.assertIn("| 0.307 s | 0.717 s | BPSK | 4 |", text)
        self.assertNotIn("-0.0 dB", text)
        rows = scan.windows_csv(self.result).splitlines()
        self.assertEqual(len(rows), 21)
        self.assertTrue(rows[0].startswith("window,start_sample,start_seconds"))


class ScanToolTests(unittest.TestCase):
    def test_bundled_recording_prepared_is_answered_uncertain(self):
        example = BACKEND / "examples" / "intelsat37e_qpsk_excerpt.sigmf"
        with tempfile.TemporaryDirectory() as folder:
            code = scan_recording.main([str(example), "--model", "demo", "--symbol-rate", "125",
                                        "--output-dir", folder])
            self.assertEqual(code, 0)
            report = (Path(folder) / "intelsat37e_qpsk_excerpt.scan.md").read_text()
            self.assertIn("Prepared first: Resampled by 2/1", report)
            self.assertIn(f"| {UNCERTAIN} | 60 | 100% |", report)

    def test_unreadable_file_returns_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "x.cf32"
            bad.write_bytes(b"123")
            self.assertEqual(scan_recording.main([str(bad), "--output-dir", folder]), 2)


if __name__ == "__main__":
    unittest.main()

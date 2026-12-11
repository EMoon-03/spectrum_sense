"""Tests for training on labeled real recordings (real_training.py, tools/train_real.py)."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

import real_training as rt
from iq_formats import load_uploads
from prepare import PrepareSettings, prepare_recording

BACKEND = Path(__file__).resolve().parents[1]
EXAMPLE = BACKEND / "examples" / "intelsat37e_qpsk_excerpt.sigmf"
sys.path.insert(0, str(BACKEND / "tools"))
import train_real  # noqa: E402


class LabelTests(unittest.TestCase):
    def test_windows_inside_clear_of_and_across_spans(self):
        spans = [rt.Span(2048, 6144, "packet")]
        labels = rt.label_windows(spans, 8, {"packet": "QPSK"}, window_size=1024, margin=0)
        self.assertEqual(labels, ["noise", "noise", "QPSK", "QPSK", "QPSK", "QPSK", "noise", "noise"])

    def test_margin_and_preamble_leave_edge_windows_out(self):
        spans = [rt.Span(2048, 6144, "packet")]
        labels = rt.label_windows(spans, 8, {"packet": "QPSK"}, window_size=1024, margin=10, skip_start=500)
        self.assertEqual(labels, ["noise", None, None, "QPSK", "QPSK", None, None, "noise"])

    def test_spans_are_at_the_recorded_rate_when_resampled(self):
        spans = [rt.Span(1024, 3072, "packet")]  # windows 2 to 5 after resampling by 2
        labels = rt.label_windows(spans, 8, {"packet": "QPSK"}, ratio=(2, 1), window_size=1024, margin=0)
        self.assertEqual(labels[2:6], ["QPSK"] * 4)
        self.assertEqual(labels[:2], ["noise", "noise"])

    def test_unmapped_labels_are_left_out(self):
        labels = rt.label_windows([rt.Span(0, 4096, "beacon")], 4, {"packet": "QPSK"}, window_size=1024, margin=0)
        self.assertEqual(labels, [None] * 4)

    def test_block_split_holds_out_whole_blocks(self):
        block, train, test = rt.block_split(80, blocks=8)
        self.assertEqual(set(block[test]), {3, 7})
        self.assertEqual(len(test), 20)
        self.assertTrue(set(train).isdisjoint(test))
        with self.assertRaises(ValueError):
            rt.block_split(5, blocks=8)


class AnnotationTests(unittest.TestCase):
    def test_bundled_excerpt_has_ten_packets(self):
        spans = rt.read_sigmf_annotations([(EXAMPLE.name, EXAMPLE.read_bytes())])
        self.assertEqual(len(spans), 10)
        self.assertEqual({s.label for s in spans}, {"packet"})
        self.assertTrue(all(s.stop - s.start > 2000 for s in spans))

    def test_detected_spans_match_the_annotations(self):
        recording = load_uploads([(EXAMPLE.name, EXAMPLE.read_bytes())])
        detected = rt.detect_spans(recording.samples)
        noted = rt.read_sigmf_annotations([(EXAMPLE.name, EXAMPLE.read_bytes())])
        for span in noted:
            self.assertTrue(any(abs(d.start - span.start) < 64 and abs(d.stop - span.stop) < 64 for d in detected))

    def test_files_without_metadata_have_no_spans(self):
        self.assertEqual(rt.read_sigmf_annotations([("x.cf32", b"\0" * 8)]), [])


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = EXAMPLE.read_bytes()
        recording = load_uploads([(EXAMPLE.name, data)])
        prepared = prepare_recording(recording, PrepareSettings(symbol_rate=125.0), limit_samples=False)
        cls.result = rt.train_with_real(
            prepared.recording.samples, rt.read_sigmf_annotations([(EXAMPLE.name, data)]), {"packet": "QPSK"},
            ratio=prepared.ratio, skip_start=256, captures_per_class=40,
        )

    def test_split_counts_add_up(self):
        r = self.result
        self.assertLessEqual(r.train_windows + r.test_windows, sum(r.labeled.values()))
        self.assertGreater(r.test_windows, 0)

    def test_real_windows_help_on_held_out_real_qpsk(self):
        before = self.result.real_before.by_class["QPSK"]
        after = self.result.real_after.by_class["QPSK"]
        self.assertGreater(after[1], before[1])  # answered more often
        self.assertEqual(after[2], 1.0)  # and right when it answered

    def test_synthetic_accuracy_is_kept(self):
        self.assertGreaterEqual(self.result.synthetic_after.top_class_accuracy,
                                self.result.synthetic_before.top_class_accuracy - 0.02)

    def test_tool_writes_a_report(self):
        with tempfile.TemporaryDirectory() as folder:
            code = train_real.main([str(EXAMPLE), "--label", "packet=QPSK", "--symbol-rate", "125",
                                    "--output-dir", folder])
            self.assertEqual(code, 0)
            self.assertIn("| Synthetic + real | real, held out |", (Path(folder) / "real_training.md").read_text())

    def test_tool_needs_a_label(self):
        with self.assertRaises(SystemExit):
            train_real.main([str(EXAMPLE)])


if __name__ == "__main__":
    unittest.main()

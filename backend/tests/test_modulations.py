"""Tests for the seven-class extended model (modulations.py)."""

import unittest

import numpy as np

import modulations as m
from signal_config import SAMPLES_PER_WINDOW, UNCERTAIN
from spectrum_sense import classify_features


class SynthesisTests(unittest.TestCase):
    def test_every_class_and_probe_has_unit_power_windows(self):
        rng = np.random.default_rng(3)
        for kind in m.EXTENDED_CLASSES + m.EXTENDED_PROBES:
            with self.subTest(kind=kind):
                windows, snr, offset = m.synthesize(kind, rng, 3, snr_db=6.0)
                self.assertEqual(windows.shape, (3, SAMPLES_PER_WINDOW))
                self.assertAlmostEqual(float(np.mean(np.abs(windows) ** 2)), 1.0, places=9)
                self.assertTrue(np.isfinite(windows).all())
                self.assertEqual(snr is None, kind == "noise")
                self.assertLessEqual(abs(offset), 0.008)

    def test_unknown_signal_type_is_refused(self):
        with self.assertRaises(ValueError):
            m.synthesize("GMSK", np.random.default_rng(0), 1)

    def test_same_seed_gives_same_capture(self):
        a = m.synthesize("FM", np.random.default_rng(5), 2)[0]
        b = m.synthesize("FM", np.random.default_rng(5), 2)[0]
        np.testing.assert_array_equal(a, b)


class ExtendedFeatureTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)

    def test_shape_and_names_agree(self):
        window = m.synthesize("8PSK", self.rng, 1, snr_db=8.0)[0][0]
        features = m.extract_extended_features(window)
        self.assertEqual(features.shape, (len(m.EXTENDED_FEATURE_NAMES),))
        self.assertEqual(len(m.EXTENDED_FEATURE_NAMES), 12)

    def test_invariant_to_amplitude_phase_and_frequency_shift(self):
        for kind in ("8PSK", "16-QAM", "AM", "FM"):
            with self.subTest(kind=kind):
                window = m.synthesize(kind, self.rng, 1, snr_db=10.0)[0][0]
                moved = 37.5 * window * np.exp(1j * (1.2 + 2 * np.pi * 0.003 * np.arange(len(window))))
                np.testing.assert_allclose(
                    m.extract_extended_features(moved), m.extract_extended_features(window),
                    rtol=1e-6, atol=1e-6,
                )

    def test_eighth_power_line_marks_8psk_and_not_16qam(self):
        line = m.EXTENDED_FEATURE_NAMES.index("eighth-power line")
        psk = m.extract_extended_features(m.synthesize("8PSK", self.rng, 1, snr_db=20.0)[0][0])[line]
        qam = m.extract_extended_features(m.synthesize("16-QAM", self.rng, 1, snr_db=20.0)[0][0])[line]
        self.assertGreater(psk, 3 * qam)

    def test_carrier_line_marks_am(self):
        line = m.EXTENDED_FEATURE_NAMES.index("carrier line")
        am = m.extract_extended_features(m.synthesize("AM", self.rng, 1, snr_db=15.0)[0][0])[line]
        fm = m.extract_extended_features(m.synthesize("FM", self.rng, 1, snr_db=15.0)[0][0])[line]
        self.assertGreater(am, 0.5)
        self.assertLess(fm, am)

    def test_zero_window_is_refused(self):
        with self.assertRaises(ValueError):
            m.extract_extended_features(np.zeros(SAMPLES_PER_WINDOW, complex))


class ExtendedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = {
            r.estimator: r
            for r in m.evaluate_extended(("logistic", "boosted trees"), seed=4,
                                         captures_per_class=40, probe_captures=8)
        }

    def test_classes_are_all_seven(self):
        self.assertEqual(set(self.reports["logistic"].model.classes), set(m.EXTENDED_CLASSES))

    def test_accuracy_is_high_when_answered(self):
        for name, report in self.reports.items():
            with self.subTest(estimator=name):
                self.assertGreater(report.top_class_accuracy, 0.85)
                self.assertGreater(report.accepted_accuracy, 0.9)

    def test_confusion_matrix_counts_every_test_window(self):
        report = self.reports["logistic"]
        self.assertEqual(int(report.confusion.sum()), report.test_windows)

    def test_unseen_multicarrier_and_fsk_are_mostly_uncertain(self):
        flags = self.reports["logistic"].probe_flag_rates[10.0]
        self.assertGreater(flags["2-FSK"], 0.5)
        self.assertGreater(flags["OFDM"], 0.5)

    def test_known_limit_a_bare_tone_is_called_am(self):
        # An unmodulated carrier is AM with no message; the model says so
        # rather than "uncertain". The README documents this limit.
        model = self.reports["logistic"].model
        rng = np.random.default_rng(9)
        rows = np.vstack([m.extract_extended_features(w) for w in m.synthesize("tone", rng, 8, snr_db=10.0)[0]])
        labels = {d.label for d in classify_features(model, rows)[1]}
        self.assertEqual(labels, {"AM"})
        self.assertNotIn(UNCERTAIN, labels)

    def test_build_extended_model_is_reproducible(self):
        a = m.build_extended_model(seed=2, captures_per_class=20)
        b = m.build_extended_model(seed=2, captures_per_class=20)
        self.assertEqual(a.distance_threshold, b.distance_threshold)


if __name__ == "__main__":
    unittest.main()

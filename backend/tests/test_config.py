"""Tests for settings read from the environment (app/config.py)."""

import unittest

from app import config


class OriginTests(unittest.TestCase):
    def test_full_origins_are_kept(self):
        self.assertEqual(config.origins("http://localhost:3000"), ["http://localhost:3000"])

    def test_a_bare_hostname_from_render_becomes_https(self):
        self.assertEqual(config.origins("spectrum-sense-web.onrender.com"),
                         ["https://spectrum-sense-web.onrender.com"])

    def test_lists_spaces_and_trailing_slashes(self):
        self.assertEqual(config.origins(" https://a.example/ , b.example ,, "),
                         ["https://a.example", "https://b.example"])

    def test_empty_means_none(self):
        self.assertEqual(config.origins(""), [])


if __name__ == "__main__":
    unittest.main()

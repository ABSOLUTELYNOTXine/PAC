import unittest

from pac_rill.utf8 import allowed_next_bytes, allowed_pac_bytes, has_pending_bytes, new_utf8_decoder


class UTF8ConstraintTests(unittest.TestCase):
    def test_initial_prefix_allows_only_valid_leading_bytes(self) -> None:
        decoder = new_utf8_decoder()
        allowed = set(allowed_next_bytes(decoder))
        self.assertIn(0x41, allowed)
        self.assertIn(0xC2, allowed)
        self.assertIn(0xF4, allowed)
        self.assertNotIn(0x80, allowed)
        self.assertNotIn(0xC0, allowed)
        self.assertNotIn(0xF5, allowed)

    def test_special_three_byte_lead_ranges(self) -> None:
        decoder = new_utf8_decoder()
        decoder.decode(bytes((0xE0,)), final=False)
        allowed = set(allowed_next_bytes(decoder))
        self.assertIn(0xA0, allowed)
        self.assertIn(0xBF, allowed)
        self.assertNotIn(0x80, allowed)

        decoder = new_utf8_decoder()
        decoder.decode(bytes((0xED,)), final=False)
        allowed = set(allowed_next_bytes(decoder))
        self.assertIn(0x80, allowed)
        self.assertIn(0x9F, allowed)
        self.assertNotIn(0xA0, allowed)

    def test_special_four_byte_lead_ranges(self) -> None:
        decoder = new_utf8_decoder()
        decoder.decode(bytes((0xF0,)), final=False)
        allowed = set(allowed_next_bytes(decoder))
        self.assertIn(0x90, allowed)
        self.assertNotIn(0x80, allowed)

        decoder = new_utf8_decoder()
        decoder.decode(bytes((0xF4,)), final=False)
        allowed = set(allowed_next_bytes(decoder))
        self.assertIn(0x8F, allowed)
        self.assertNotIn(0x90, allowed)

    def test_pending_state_clears_after_complete_character(self) -> None:
        decoder = new_utf8_decoder()
        decoder.decode("🌊".encode("utf-8"), final=False)
        self.assertFalse(has_pending_bytes(decoder))

    def test_pac_generation_is_ascii_only(self) -> None:
        decoder = new_utf8_decoder()
        allowed = set(allowed_pac_bytes(decoder))
        self.assertIn(ord("A"), allowed)
        self.assertIn(ord(" "), allowed)
        self.assertIn(10, allowed)
        self.assertNotIn(0xD0, allowed)
        self.assertNotIn(0xC3, allowed)
        self.assertTrue(all(value < 128 for value in allowed))

    def test_pac_generation_does_not_continue_non_ascii_prefixes(self) -> None:
        decoder = new_utf8_decoder()
        decoder.decode(bytes((0xD0,)), final=False)
        self.assertEqual(allowed_pac_bytes(decoder), [])


if __name__ == "__main__":
    unittest.main()

import unittest

import torch

from pac_rill.chat import RillChatSession
from pac_rill.model import PACRillConfig, PACRillLM


class ChatTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(5)
        self.model = PACRillLM(
            PACRillConfig(d_model=16, memory_window=3, microsteps=1)
        ).eval()
        with torch.no_grad():
            self.model.output_bias.fill_(-12.0)
            self.model.output_bias[65] = 12.0

    def test_chat_session_returns_ascii_and_keeps_state(self) -> None:
        chat = RillChatSession(self.model, max_new_bytes=8, temperature=0, top_k=1)
        first = chat.respond("Hello.")
        self.assertTrue(first)
        self.assertTrue(first.isascii())
        self.assertIsNotNone(chat.state)
        self.assertEqual(chat.turn, 1)

        second = chat.respond("How are you?")
        self.assertTrue(second.isascii())
        self.assertEqual(chat.turn, 2)
        self.assertIsNotNone(chat.state)

    def test_chat_rejects_non_english_input(self) -> None:
        chat = RillChatSession(self.model)
        with self.assertRaises(ValueError):
            chat.respond("\u041f\u0440\u0438\u0432\u0435\u0442")

    def test_chat_rejects_oversized_message(self) -> None:
        chat = RillChatSession(self.model)
        with self.assertRaisesRegex(ValueError, "limited to 1000"):
            chat.respond("A" * 1001)

    def test_reset_clears_recurrent_conversation_state(self) -> None:
        chat = RillChatSession(self.model, max_new_bytes=4, temperature=0, top_k=1)
        chat.respond("Hello.")
        self.assertIsNotNone(chat.state)
        chat.reset()
        self.assertIsNone(chat.state)
        self.assertEqual(chat.turn, 0)


if __name__ == "__main__":
    unittest.main()

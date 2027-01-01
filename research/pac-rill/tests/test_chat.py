import unittest
from unittest.mock import patch

import torch

from pac_rill.chat import RillChatSession
from pac_rill.codec import ByteCodec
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

    def test_chat_session_returns_ascii_and_keeps_transcript(self) -> None:
        chat = RillChatSession(
            self.model,
            max_new_bytes=8,
            temperature=0,
            top_k=1,
        )
        first = chat.respond("Hello.")
        self.assertTrue(first)
        self.assertTrue(first.isascii())
        self.assertIsNotNone(chat.state)
        self.assertEqual(chat.turn, 1)
        self.assertEqual(chat.messages[-2]["content"], "Hello.")
        self.assertEqual(chat.messages[-1]["content"], first)

        second = chat.respond("How are you?")
        self.assertTrue(second.isascii())
        self.assertEqual(chat.turn, 2)
        self.assertEqual(chat.messages[-4]["content"], "Hello.")
        self.assertEqual(chat.messages[-2]["content"], "How are you?")

    def test_next_prompt_contains_the_actual_previous_turns(self) -> None:
        chat = RillChatSession(
            self.model,
            max_new_bytes=8,
            temperature=0,
            top_k=1,
        )
        chat.respond("My name is Alex.")
        chat.respond("I am testing the dialogue memory.")
        retained, prompt = chat._build_prompt("What is my name?")
        readable = ByteCodec.decode(prompt)
        self.assertIn("My name is Alex.", readable)
        self.assertIn("I am testing the dialogue memory.", readable)
        self.assertIn("What is my name?", readable)
        self.assertEqual(retained[-1]["content"], "What is my name?")

    def test_context_trimming_removes_only_complete_old_turns(self) -> None:
        chat = RillChatSession(
            self.model,
            max_new_bytes=8,
            temperature=0,
            top_k=1,
            max_context_tokens=1024,
        )
        chat.messages.extend(
            [
                {"role": "user", "content": "OLD_TOPIC " * 45},
                {"role": "assistant", "content": "OLD_REPLY " * 35},
                {"role": "user", "content": "RECENT_TOPIC " * 8},
                {"role": "assistant", "content": "RECENT_REPLY " * 8},
            ]
        )
        retained, prompt = chat._build_prompt("CURRENT_QUESTION")
        readable = ByteCodec.decode(prompt)
        self.assertNotIn("OLD_TOPIC", readable)
        self.assertNotIn("OLD_REPLY", readable)
        self.assertIn("RECENT_TOPIC", readable)
        self.assertIn("RECENT_REPLY", readable)
        self.assertIn("CURRENT_QUESTION", readable)
        self.assertEqual(retained[1]["role"], "user")
        self.assertIn("RECENT_TOPIC", retained[1]["content"])

    def test_chat_rejects_non_english_input_without_mutating_history(self) -> None:
        chat = RillChatSession(self.model)
        original = [dict(message) for message in chat.messages]
        with self.assertRaises(ValueError):
            chat.respond("Привет")
        self.assertEqual(chat.messages, original)
        self.assertEqual(chat.turn, 0)

    def test_chat_rejects_oversized_message(self) -> None:
        chat = RillChatSession(self.model)
        with self.assertRaisesRegex(ValueError, "limited to 1000"):
            chat.respond("A" * 1001)

    def test_reset_clears_transcript_and_turn_count(self) -> None:
        chat = RillChatSession(
            self.model,
            max_new_bytes=4,
            temperature=0,
            top_k=1,
        )
        chat.respond("Hello.")
        self.assertGreater(len(chat.messages), 1)
        self.assertIsNotNone(chat.state)
        chat.reset()
        self.assertEqual(chat.messages, chat._initial_messages())
        self.assertIsNone(chat.state)
        self.assertEqual(chat.turn, 0)

    def test_generation_failure_does_not_commit_a_partial_turn(self) -> None:
        chat = RillChatSession(self.model)
        original = [dict(message) for message in chat.messages]
        with patch(
            "pac_rill.chat.generate_reply",
            side_effect=RuntimeError("synthetic generation failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic generation failure"):
                chat.respond("This turn must not be committed.")
        self.assertEqual(chat.messages, original)
        self.assertEqual(chat.turn, 0)


if __name__ == "__main__":
    unittest.main()

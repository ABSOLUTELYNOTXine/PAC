import sys
import unittest
from pathlib import Path

import torch

CHAT_ROOT = Path(__file__).resolve().parents[1]
if str(CHAT_ROOT) not in sys.path:
    sys.path.insert(0, str(CHAT_ROOT))

from chat_smollm2 import (
    EXAMPLE_MESSAGES,
    NO_WORLD_OBSERVATION_REPLY,
    SYSTEM_PROMPT,
    SmolRillChatSession,
    is_world_observation_request,
    sanitize_pac_text,
)


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 2

    def __init__(self) -> None:
        self.contexts: list[list[dict[str, str]]] = []

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ):
        snapshot = [dict(message) for message in messages]
        self.contexts.append(snapshot)
        token_count = sum(5 + len(message["content"]) // 2 for message in messages)
        token_count = max(1, token_count)
        input_ids = torch.ones((1, token_count), dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
        }

    def decode(
        self,
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    ):
        return "Hello. I am PAC-Rill."


class FakeModel:
    def __init__(self) -> None:
        self.fail_next = False
        self.calls = 0

    def generate(self, **kwargs):
        self.calls += 1
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("synthetic generation failure")
        input_ids = kwargs["input_ids"]
        suffix = torch.tensor([[3, 4]], dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat((input_ids, suffix), dim=1)


class SmolRillChatTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = FakeModel()
        self.tokenizer = FakeTokenizer()
        self.chat = SmolRillChatSession(
            self.model,
            self.tokenizer,
            torch.device("cpu"),
            temperature=0,
        )

    def test_first_reply_is_saved_and_ascii(self) -> None:
        reply = self.chat.respond("Hello.")
        self.assertEqual(reply, "Hello. I am PAC-Rill.")
        self.assertTrue(reply.isascii())
        self.assertEqual(self.chat.turn, 1)
        self.assertEqual(
            [message["role"] for message in self.chat.messages[-2:]],
            ["user", "assistant"],
        )
        self.assertEqual(
            self.chat.messages[1:1 + len(EXAMPLE_MESSAGES)],
            list(EXAMPLE_MESSAGES),
        )

    def test_multi_turn_history_is_provided_to_the_model(self) -> None:
        self.chat.respond("My name is Alex.")
        self.chat.respond("What did I just tell you?")
        second_context = self.tokenizer.contexts[1]
        self.assertEqual(
            [message["role"] for message in second_context[-3:]],
            ["user", "assistant", "user"],
        )
        self.assertEqual(second_context[-3]["content"], "My name is Alex.")
        self.assertEqual(second_context[-1]["content"], "What did I just tell you?")
        self.assertEqual(
            second_context[1:1 + len(EXAMPLE_MESSAGES)],
            list(EXAMPLE_MESSAGES),
        )
        self.assertEqual(self.chat.turn, 2)

    def test_old_turns_are_removed_only_after_successful_generation(self) -> None:
        chat = SmolRillChatSession(
            self.model,
            self.tokenizer,
            torch.device("cpu"),
            temperature=0,
            max_history_turns=1,
        )
        chat.respond("First topic.")
        chat.respond("Second topic.")
        self.assertEqual(len(chat.messages), chat.history_start + 2)
        self.assertEqual(chat.messages[chat.history_start]["content"], "Second topic.")
        self.assertEqual(chat.messages[chat.history_start + 1]["role"], "assistant")
        self.assertEqual(chat.messages[1:chat.history_start], list(EXAMPLE_MESSAGES))
        self.assertEqual(chat.turn, 2)

    def test_reset_clears_history_and_turn_count(self) -> None:
        self.chat.respond("Remember this temporarily.")
        self.chat.reset()
        self.assertEqual(self.chat.turn, 0)
        self.assertEqual(
            self.chat.messages,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                *(dict(message) for message in EXAMPLE_MESSAGES),
            ],
        )

    def test_non_ascii_user_input_is_rejected_without_mutating_history(self) -> None:
        original = [dict(message) for message in self.chat.messages]
        with self.assertRaises(ValueError):
            self.chat.respond("Привет")
        self.assertEqual(self.chat.messages, original)
        self.assertEqual(self.chat.turn, 0)

    def test_context_overflow_restores_all_previous_messages(self) -> None:
        chat = SmolRillChatSession(
            self.model,
            self.tokenizer,
            torch.device("cpu"),
            temperature=0,
            max_context_tokens=1000,
        )
        chat.respond("Keep this earlier topic.")
        original = [dict(message) for message in chat.messages]
        with self.assertRaisesRegex(ValueError, "prompt is too long"):
            chat.respond("A" * 900)
        self.assertEqual(chat.messages, original)
        self.assertEqual(chat.turn, 1)

    def test_world_observation_question_is_grounded_without_calling_model(self) -> None:
        reply = self.chat.respond("What can you see in my Minecraft world?")
        self.assertEqual(reply, NO_WORLD_OBSERVATION_REPLY)
        self.assertEqual(self.model.calls, 0)
        self.assertEqual(self.chat.turn, 1)
        self.assertEqual(self.chat.messages[-2]["content"], "What can you see in my Minecraft world?")
        self.assertEqual(self.chat.messages[-1]["content"], NO_WORLD_OBSERVATION_REPLY)

    def test_observation_classifier_does_not_match_general_questions(self) -> None:
        self.assertTrue(is_world_observation_request("Where are you?"))
        self.assertTrue(is_world_observation_request("Why do you say you cannot see it?"))
        self.assertTrue(is_world_observation_request("Do you see a zombie?"))
        self.assertTrue(is_world_observation_request("Which blocks are around you?"))
        self.assertTrue(is_world_observation_request("What is in your inventory?"))
        self.assertFalse(is_world_observation_request("Can you see why this code fails?"))
        self.assertFalse(is_world_observation_request("Tell me about cave ecosystems."))

    def test_generation_failure_restores_conversation(self) -> None:
        self.chat.respond("The first turn.")
        original = [dict(message) for message in self.chat.messages]
        self.model.fail_next = True
        with self.assertRaisesRegex(RuntimeError, "synthetic generation failure"):
            self.chat.respond("The second turn.")
        self.assertEqual(self.chat.messages, original)
        self.assertEqual(self.chat.turn, 1)

    def test_ascii_sanitizer_removes_non_ascii_characters(self) -> None:
        self.assertEqual(sanitize_pac_text("Hello Привет!"), "Hello !")
        self.assertEqual(sanitize_pac_text("  PAC-Rill  "), "PAC-Rill")


if __name__ == "__main__":
    unittest.main()

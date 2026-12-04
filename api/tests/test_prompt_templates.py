import unittest

from prompt_templates import DEFAULT_SYSTEM_PROMPT, build_prompt_messages


class PromptTemplateTests(unittest.TestCase):
    def test_adds_default_system_prompt(self):
        messages = [{"role": "user", "content": "Hello"}]

        result = build_prompt_messages(messages)

        self.assertEqual(result[0]["role"], "system")
        self.assertEqual(result[0]["content"], DEFAULT_SYSTEM_PROMPT)
        self.assertEqual(result[1], messages[0])

    def test_preserves_existing_system_instructions(self):
        messages = [
            {"role": "system", "content": "Use concise answers."},
            {"role": "user", "content": "Explain Python."},
        ]

        result = build_prompt_messages(messages)

        self.assertEqual(len(result), 2)
        self.assertIn(DEFAULT_SYSTEM_PROMPT, result[0]["content"])
        self.assertIn("Use concise answers.", result[0]["content"])
        self.assertEqual(result[1]["content"], "Explain Python.")

    def test_combines_multiple_system_messages(self):
        messages = [
            {"role": "system", "content": "Instruction one."},
            {"role": "user", "content": "Question."},
            {"role": "system", "content": "Instruction two."},
        ]

        result = build_prompt_messages(messages)

        self.assertEqual(len(result), 2)
        self.assertIn("Instruction one.", result[0]["content"])
        self.assertIn("Instruction two.", result[0]["content"])
        self.assertEqual(result[1]["content"], "Question.")

    def test_custom_system_prompt(self):
        result = build_prompt_messages(
            [{"role": "user", "content": "Hello"}],
            system_prompt="You are a coding assistant.",
        )

        self.assertEqual(
            result[0]["content"],
            "You are a coding assistant.",
        )

    def test_does_not_modify_original_messages(self):
        messages = [
            {"role": "system", "content": "Extra instruction."},
            {"role": "user", "content": "Hello"},
        ]
        original = [dict(message) for message in messages]

        build_prompt_messages(messages)

        self.assertEqual(messages, original)

    def test_preserves_order_of_non_system_messages(self):
        messages = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Follow-up"},
        ]

        result = build_prompt_messages(messages)

        self.assertEqual(
            result[1:],
            messages,
        )


if __name__ == "__main__":
    unittest.main()

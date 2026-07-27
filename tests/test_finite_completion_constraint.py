"""Tokenizer-exact finite-choice decoding failure injections."""

from __future__ import annotations

import unittest

from switchdoor_mvp.model_backend import BackendError, finite_completion_constraint


class _Row:
    def __init__(self, values: list[int]) -> None:
        self.values = values

    def __getitem__(self, item):
        return _Row(self.values[item])

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.values)


class _Tokenizer:
    eos_token_id = 99

    def __init__(self, mapping: dict[str, list[int]]) -> None:
        self.mapping = mapping
        self.reverse = {tuple(value): key for key, value in mapping.items()}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        if add_special_tokens:
            raise AssertionError
        return list(self.mapping[text])

    def decode(
        self,
        ids,
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        if not skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError
        return self.reverse.get(tuple(ids), "not-a-round-trip")


class FiniteCompletionConstraintTests(unittest.TestCase):
    def test_trie_allows_only_prefixes_of_registered_completions(self) -> None:
        tokenizer = _Tokenizer({"A": [1, 2], "B": [1, 3]})
        constraint, report = finite_completion_constraint(
            processor=tokenizer,
            allowed_completions=("A", "B"),
            prompt_tokens=2,
            max_new_tokens=3,
        )
        self.assertEqual(constraint(0, _Row([7, 8])), [1])
        self.assertEqual(constraint(0, _Row([7, 8, 1])), [2, 3])
        self.assertEqual(constraint(0, _Row([7, 8, 1, 2])), [99])
        self.assertEqual(report["mode"], "finite_choice")
        self.assertEqual(report["choice_count"], 2)

    def test_budget_roundtrip_collision_and_off_trie_fail_closed(self) -> None:
        tokenizer = _Tokenizer({"A": [1, 2], "B": [1, 3]})
        with self.assertRaisesRegex(BackendError, "cannot fit"):
            finite_completion_constraint(
                processor=tokenizer,
                allowed_completions=("A", "B"),
                prompt_tokens=0,
                max_new_tokens=2,
            )
        constraint, _ = finite_completion_constraint(
            processor=tokenizer,
            allowed_completions=("A", "B"),
            prompt_tokens=0,
            max_new_tokens=3,
        )
        with self.assertRaisesRegex(BackendError, "left the finite"):
            constraint(0, _Row([42]))

        collision = _Tokenizer({"A": [1], "B": [1]})
        # The fake tokenizer's reverse mapping makes one spelling fail the
        # round-trip check before the identical token sequence can be accepted.
        with self.assertRaisesRegex(BackendError, "round-trip|identically"):
            finite_completion_constraint(
                processor=collision,
                allowed_completions=("A", "B"),
                prompt_tokens=0,
                max_new_tokens=2,
            )


if __name__ == "__main__":
    unittest.main()

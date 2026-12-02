"""
Tests for previously untested parts of nanochat/engine.py:
- use_calculator
- sample_next_token
- RowState

Run: python -m pytest tests/test_engine_extra.py -v
"""

import torch
import pytest

from nanochat.engine import use_calculator, sample_next_token, RowState


class TestUseCalculator:
    """Tests for the use_calculator safe expression evaluator."""

    def test_basic_addition(self):
        assert use_calculator("2+3") == 5

    def test_multiplication(self):
        assert use_calculator("6*7") == 42

    def test_division(self):
        assert use_calculator("10/2") == 5.0

    def test_parentheses(self):
        assert use_calculator("(2+3)*4") == 20

    def test_float_result(self):
        result = use_calculator("7/3")
        assert abs(result - 2.3333) < 0.01

    def test_power_disallowed(self):
        assert use_calculator("2**10") is None

    def test_comma_removal(self):
        assert use_calculator("1,000+2,000") == 3000

    def test_string_count(self):
        assert use_calculator("'hello'.count('l')") == 2

    def test_string_count_case_sensitive(self):
        assert use_calculator("'Hello'.count('h')") == 0

    def test_no_count_returns_none(self):
        # String expressions without .count() are rejected
        assert use_calculator("'hello'.upper()") is None

    def test_dangerous_import_blocked(self):
        assert use_calculator("import os") is None

    def test_dangerous_exec_blocked(self):
        assert use_calculator("exec('print(1)')") is None

    def test_dangerous_dunder_blocked(self):
        assert use_calculator("''.__class__") is None

    def test_disallowed_chars(self):
        assert use_calculator("import os; os.system('ls')") is None

    def test_empty_expression(self):
        # Pure spaces result in all chars being in allowed set but no .count()
        # and not all in math set
        result = use_calculator("   ")
        assert result is None or result == 0

    def test_zero_division(self):
        result = use_calculator("1/0")
        assert result is None


class TestSampleNextToken:
    """Tests for sample_next_token."""

    def test_temperature_zero_argmax(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 0.5]])
        rng = torch.Generator()
        rng.manual_seed(42)
        token = sample_next_token(logits, rng, temperature=0.0)
        assert token.shape == (1, 1)
        assert token.item() == 2  # argmax of [1, 2, 3, 0.5]

    def test_temperature_zero_batch(self):
        logits = torch.tensor([
            [1.0, 5.0, 0.0],
            [0.0, 0.0, 10.0],
        ])
        rng = torch.Generator()
        rng.manual_seed(42)
        tokens = sample_next_token(logits, rng, temperature=0.0)
        assert tokens.shape == (2, 1)
        assert tokens[0].item() == 1
        assert tokens[1].item() == 2

    def test_returns_valid_indices(self):
        vocab_size = 100
        logits = torch.randn(4, vocab_size)
        rng = torch.Generator()
        rng.manual_seed(42)
        tokens = sample_next_token(logits, rng, temperature=1.0)
        assert tokens.shape == (4, 1)
        assert (tokens >= 0).all()
        assert (tokens < vocab_size).all()

    def test_top_k_restricts_range(self):
        vocab_size = 1000
        # Make one token have much higher logit
        logits = torch.zeros(1, vocab_size)
        logits[0, 42] = 100.0
        rng = torch.Generator()
        rng.manual_seed(42)
        token = sample_next_token(logits, rng, temperature=1.0, top_k=1)
        assert token.item() == 42

    def test_reproducibility_with_seed(self):
        logits = torch.randn(1, 50)
        rng1 = torch.Generator()
        rng1.manual_seed(123)
        t1 = sample_next_token(logits, rng1, temperature=1.0)

        rng2 = torch.Generator()
        rng2.manual_seed(123)
        t2 = sample_next_token(logits, rng2, temperature=1.0)
        assert t1.item() == t2.item()

    def test_negative_temperature_raises(self):
        logits = torch.randn(1, 10)
        rng = torch.Generator()
        with pytest.raises(AssertionError):
            sample_next_token(logits, rng, temperature=-1.0)


class TestRowState:
    """Tests for RowState per-row generation state."""

    def test_default_state(self):
        state = RowState()
        assert state.current_tokens == []
        assert len(state.forced_tokens) == 0
        assert state.in_python_block is False
        assert state.python_expr_tokens == []
        assert state.completed is False

    def test_with_initial_tokens(self):
        state = RowState(current_tokens=[1, 2, 3])
        assert state.current_tokens == [1, 2, 3]

    def test_forced_tokens_queue(self):
        state = RowState()
        state.forced_tokens.append(10)
        state.forced_tokens.append(20)
        assert state.forced_tokens.popleft() == 10
        assert state.forced_tokens.popleft() == 20

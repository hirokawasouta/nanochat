"""
Tests for nanochat/core_eval.py - CORE evaluation prompt rendering and utilities.

Run: python -m pytest tests/test_core_eval.py -v
"""

import torch
import pytest

from nanochat.core_eval import (
    render_prompts_mc,
    render_prompts_schema,
    render_prompts_lm,
    find_common_length,
    stack_sequences,
)


class TestFindCommonLength:
    """Tests for find_common_length prefix/suffix detection."""

    def test_common_prefix(self):
        seqs = [[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 3, 6]]
        assert find_common_length(seqs, direction='left') == 3

    def test_no_common_prefix(self):
        seqs = [[1, 2], [3, 4]]
        assert find_common_length(seqs, direction='left') == 0

    def test_identical_sequences(self):
        seqs = [[1, 2, 3], [1, 2, 3]]
        assert find_common_length(seqs, direction='left') == 3

    def test_common_suffix(self):
        seqs = [[10, 20, 3, 4, 5], [30, 40, 3, 4, 5], [50, 60, 3, 4, 5]]
        assert find_common_length(seqs, direction='right') == 3

    def test_no_common_suffix(self):
        seqs = [[1, 2], [3, 4]]
        assert find_common_length(seqs, direction='right') == 0

    def test_single_sequence(self):
        seqs = [[1, 2, 3]]
        assert find_common_length(seqs, direction='left') == 3

    def test_different_lengths_prefix(self):
        seqs = [[1, 2, 3], [1, 2, 3, 4, 5]]
        assert find_common_length(seqs, direction='left') == 3

    def test_different_lengths_suffix(self):
        seqs = [[3, 4, 5], [1, 2, 3, 4, 5]]
        assert find_common_length(seqs, direction='right') == 3


class TestStackSequences:
    """Tests for stack_sequences tensor padding."""

    def test_basic_padding(self):
        tokens = [[1, 2, 3], [4, 5]]
        result = stack_sequences(tokens, pad_token_id=0)
        assert result.shape == (2, 3)
        assert result[0].tolist() == [1, 2, 3]
        assert result[1].tolist() == [4, 5, 0]

    def test_no_padding_needed(self):
        tokens = [[1, 2], [3, 4]]
        result = stack_sequences(tokens, pad_token_id=0)
        assert result.shape == (2, 2)
        assert result[0].tolist() == [1, 2]
        assert result[1].tolist() == [3, 4]

    def test_single_sequence(self):
        tokens = [[10, 20, 30]]
        result = stack_sequences(tokens, pad_token_id=-1)
        assert result.shape == (1, 3)
        assert result[0].tolist() == [10, 20, 30]

    def test_custom_pad_token(self):
        tokens = [[1], [2, 3, 4]]
        result = stack_sequences(tokens, pad_token_id=999)
        assert result[0].tolist() == [1, 999, 999]


class TestRenderPromptsMC:
    """Tests for render_prompts_mc."""

    def test_basic_mc(self):
        item = {
            'query': 'What is 2+2?',
            'choices': ['3', '4', '5'],
            'gold': 1,
        }
        prompts = render_prompts_mc(item, continuation_delimiter=" Answer:")
        assert len(prompts) == 3
        assert "What is 2+2?" in prompts[0]
        assert "Answer:" in prompts[0]
        assert prompts[0].endswith("3")
        assert prompts[1].endswith("4")
        assert prompts[2].endswith("5")

    def test_mc_with_fewshot(self):
        item = {
            'query': 'Q2',
            'choices': ['A', 'B'],
            'gold': 0,
        }
        fewshot = [{
            'query': 'Q1',
            'choices': ['X', 'Y'],
            'gold': 0,
        }]
        prompts = render_prompts_mc(item, " ->", fewshot_examples=fewshot)
        assert len(prompts) == 2
        # Fewshot example should appear before the actual item
        assert "Q1" in prompts[0]
        assert "Q2" in prompts[0]


class TestRenderPromptsSchema:
    """Tests for render_prompts_schema."""

    def test_basic_schema(self):
        item = {
            'context_options': ['The cat sat on the mat', 'The dog sat on the mat'],
            'continuation': 'It was comfortable.',
            'gold': 0,
        }
        prompts = render_prompts_schema(item, continuation_delimiter=" ")
        assert len(prompts) == 2
        assert "cat" in prompts[0]
        assert "dog" in prompts[1]
        assert "comfortable" in prompts[0]
        assert "comfortable" in prompts[1]


class TestRenderPromptsLM:
    """Tests for render_prompts_lm."""

    def test_basic_lm(self):
        item = {
            'context': 'The quick brown fox',
            'continuation': ' jumps over the lazy dog',
        }
        prompts = render_prompts_lm(item, continuation_delimiter="")
        assert len(prompts) == 2
        # First prompt is without continuation
        assert "quick brown fox" in prompts[0]
        assert "jumps" not in prompts[0]
        # Second prompt has continuation
        assert "jumps over the lazy dog" in prompts[1]

    def test_lm_with_fewshot(self):
        item = {
            'context': 'Context2',
            'continuation': ' cont2',
        }
        fewshot = [{
            'context': 'Context1',
            'continuation': ' cont1',
        }]
        prompts = render_prompts_lm(item, "", fewshot_examples=fewshot)
        assert len(prompts) == 2
        assert "Context1" in prompts[0]
        assert "Context2" in prompts[0]

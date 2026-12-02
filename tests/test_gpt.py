"""
Tests for nanochat/gpt.py - GPT model definition and utilities.

Run: python -m pytest tests/test_gpt.py -v
"""

import torch
import pytest

from nanochat.gpt import GPTConfig, GPT, norm, apply_rotary_emb, has_ve


class TestGPTConfig:
    """Tests for GPTConfig dataclass."""

    def test_defaults(self):
        config = GPTConfig()
        assert config.sequence_len == 2048
        assert config.vocab_size == 32768
        assert config.n_layer == 12
        assert config.n_head == 6
        assert config.n_kv_head == 6
        assert config.n_embd == 768

    def test_custom_config(self):
        config = GPTConfig(n_layer=2, n_head=2, n_kv_head=2, n_embd=64, vocab_size=256)
        assert config.n_layer == 2
        assert config.n_head == 2
        assert config.n_embd == 64


class TestNorm:
    """Tests for the RMS norm function."""

    def test_output_shape(self):
        x = torch.randn(2, 4, 8)
        y = norm(x)
        assert y.shape == x.shape

    def test_normalized_magnitude(self):
        x = torch.randn(1, 1, 64)
        y = norm(x)
        rms = (y ** 2).mean(dim=-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)


class TestApplyRotaryEmb:
    """Tests for apply_rotary_emb."""

    def test_output_shape(self):
        B, T, H, D = 2, 4, 3, 8
        x = torch.randn(B, T, H, D)
        cos = torch.ones(1, T, 1, D // 2)
        sin = torch.zeros(1, T, 1, D // 2)
        y = apply_rotary_emb(x, cos, sin)
        assert y.shape == x.shape

    def test_identity_rotation(self):
        B, T, H, D = 1, 2, 1, 4
        x = torch.randn(B, T, H, D)
        cos = torch.ones(1, T, 1, D // 2)
        sin = torch.zeros(1, T, 1, D // 2)
        y = apply_rotary_emb(x, cos, sin)
        assert torch.allclose(y, x, atol=1e-6)


class TestHasVE:
    """Tests for has_ve (value embedding) alternating pattern."""

    def test_even_layers(self):
        # n_layer=4: last layer is idx 3 (odd). has_ve for idx with same parity as last.
        assert has_ve(1, 4) is True
        assert has_ve(3, 4) is True
        assert has_ve(0, 4) is False
        assert has_ve(2, 4) is False

    def test_odd_layers(self):
        # n_layer=3: last layer is idx 2 (even). has_ve for even indices.
        assert has_ve(0, 3) is True
        assert has_ve(2, 3) is True
        assert has_ve(1, 3) is False

    def test_single_layer(self):
        assert has_ve(0, 1) is True


class TestGPTModel:
    """Tests for GPT model instantiation and forward pass on CPU."""

    @pytest.fixture
    def small_config(self):
        return GPTConfig(
            sequence_len=32,
            vocab_size=256,
            n_layer=2,
            n_head=2,
            n_kv_head=2,
            n_embd=64,
            window_pattern="L",
        )

    @pytest.fixture
    def model(self, small_config):
        with torch.device("cpu"):
            m = GPT(small_config)
        m.init_weights()
        return m

    def test_model_creation(self, model, small_config):
        assert model.config.n_layer == small_config.n_layer
        assert model.config.n_embd == small_config.n_embd

    def test_get_device(self, model):
        assert model.get_device() == torch.device("cpu")

    def test_forward_shape(self, model, small_config):
        B, T = 2, 16
        ids = torch.randint(0, small_config.vocab_size, (B, T))
        logits = model(ids)
        assert logits.shape == (B, T, small_config.vocab_size)

    def test_forward_with_targets(self, model, small_config):
        B, T = 2, 16
        ids = torch.randint(0, small_config.vocab_size, (B, T))
        targets = torch.randint(0, small_config.vocab_size, (B, T))
        loss = model(ids, targets)
        assert loss.shape == ()
        assert loss.item() > 0

    def test_estimate_flops(self, model):
        flops = model.estimate_flops()
        assert isinstance(flops, (int, float))
        assert flops > 0

    def test_num_scaling_params(self, model):
        params = model.num_scaling_params()
        assert isinstance(params, dict)
        assert 'total' in params
        assert params['total'] > 0
        assert params['total'] == sum(p.numel() for p in model.parameters())

    def test_window_sizes(self, model, small_config):
        sizes = model.window_sizes
        assert len(sizes) == small_config.n_layer
        # All L pattern -> all full context
        for ws in sizes:
            assert ws == (small_config.sequence_len, 0)

    def test_sliding_window_pattern(self):
        config = GPTConfig(
            sequence_len=2048, vocab_size=256, n_layer=4,
            n_head=2, n_kv_head=2, n_embd=64, window_pattern="SL",
        )
        with torch.device("cpu"):
            m = GPT(config)
        # Pattern "SL" tiled: S, L, S, L but last layer always L
        assert m.window_sizes[-1] == (2048, 0)
        # First layer is S (short window), should be less than full context
        assert m.window_sizes[0][0] < 2048

"""
Tests for nanochat/common.py - common utility functions.

Run: python -m pytest tests/test_common.py -v
"""

import os
import logging
import pytest
import torch

from nanochat.common import (
    ColoredFormatter,
    get_base_dir,
    print0,
    is_ddp_requested,
    is_ddp_initialized,
    get_dist_info,
    autodetect_device_type,
    DummyWandb,
    get_peak_flops,
)


class TestGetBaseDir:
    """Tests for get_base_dir."""

    def test_returns_string(self):
        result = get_base_dir()
        assert isinstance(result, str)

    def test_directory_exists(self):
        result = get_base_dir()
        assert os.path.isdir(result)

    def test_respects_env_var(self, tmp_path, monkeypatch):
        custom_dir = str(tmp_path / "custom_nanochat")
        monkeypatch.setenv("NANOCHAT_BASE_DIR", custom_dir)
        result = get_base_dir()
        assert result == custom_dir
        assert os.path.isdir(custom_dir)

    def test_default_is_in_cache(self, monkeypatch):
        monkeypatch.delenv("NANOCHAT_BASE_DIR", raising=False)
        result = get_base_dir()
        assert ".cache" in result or "nanochat" in result


class TestColoredFormatter:
    """Tests for the ColoredFormatter logging formatter."""

    def test_format_info(self):
        fmt = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="Test 100 GB message", args=(), exc_info=None,
        )
        result = fmt.format(record)
        assert "Test" in result
        assert "100 GB" in result

    def test_format_warning(self):
        fmt = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name="test", level=logging.WARNING, pathname="", lineno=0,
            msg="A warning", args=(), exc_info=None,
        )
        result = fmt.format(record)
        assert "warning" in result.lower()

    def test_format_error(self):
        fmt = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name="test", level=logging.ERROR, pathname="", lineno=0,
            msg="An error", args=(), exc_info=None,
        )
        result = fmt.format(record)
        assert "error" in result.lower()


class TestPrint0:
    """Tests for print0 (only prints on rank 0)."""

    def test_prints_on_rank_zero(self, capsys, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        print0("hello from rank 0")
        captured = capsys.readouterr()
        assert "hello from rank 0" in captured.out

    def test_silent_on_nonzero_rank(self, capsys, monkeypatch):
        monkeypatch.setenv("RANK", "1")
        print0("should not print")
        captured = capsys.readouterr()
        assert captured.out == ""

    def test_defaults_to_rank_zero(self, capsys, monkeypatch):
        monkeypatch.delenv("RANK", raising=False)
        print0("default rank")
        captured = capsys.readouterr()
        assert "default rank" in captured.out


class TestDDPUtils:
    """Tests for DDP detection utilities."""

    def test_ddp_not_requested_without_env(self, monkeypatch):
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            monkeypatch.delenv(key, raising=False)
        assert is_ddp_requested() is False

    def test_ddp_requested_with_env(self, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
        assert is_ddp_requested() is True

    def test_ddp_not_initialized(self):
        # In test env, dist is not initialized
        assert is_ddp_initialized() is False

    def test_get_dist_info_no_ddp(self, monkeypatch):
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            monkeypatch.delenv(key, raising=False)
        ddp, rank, local_rank, world_size = get_dist_info()
        assert ddp is False
        assert rank == 0
        assert local_rank == 0
        assert world_size == 1


class TestAutodetectDeviceType:
    """Tests for autodetect_device_type."""

    def test_returns_valid_device(self):
        device = autodetect_device_type()
        assert device in ("cuda", "mps", "cpu")


class TestDummyWandb:
    """Tests for the DummyWandb stub."""

    def test_log_noop(self):
        wb = DummyWandb()
        wb.log({"loss": 1.0}, step=1)

    def test_finish_noop(self):
        wb = DummyWandb()
        wb.finish()


class TestGetPeakFlops:
    """Tests for get_peak_flops GPU lookup table."""

    def test_h100(self):
        flops = get_peak_flops("NVIDIA H100 80GB HBM3")
        assert flops == 989e12

    def test_a100(self):
        flops = get_peak_flops("NVIDIA A100-SXM4-80GB")
        assert flops == 312e12

    def test_h100_pcie(self):
        flops = get_peak_flops("NVIDIA H100 PCIe")
        assert flops == 756e12

    def test_rtx_4090(self):
        flops = get_peak_flops("NVIDIA GeForce RTX 4090")
        assert flops == 165.2e12

    def test_unknown_returns_inf(self):
        flops = get_peak_flops("Some Unknown GPU Model XYZ")
        assert flops == float('inf')

    def test_case_insensitive(self):
        flops = get_peak_flops("nvidia a100")
        assert flops == 312e12

"""
Tests for nanochat/report.py - training report generation utilities.

Run: python -m pytest tests/test_report.py -v
"""

import os
import datetime
import pytest

from nanochat.report import (
    run_command,
    get_system_info,
    estimate_cost,
    slugify,
    extract,
    extract_timestamp,
    Report,
)


class TestRunCommand:
    """Tests for run_command shell helper."""

    def test_echo(self):
        result = run_command("echo hello")
        assert result == "hello"

    def test_failed_command_returns_none(self):
        result = run_command("false")
        assert result is None or result == ""

    def test_nonexistent_command_returns_none(self):
        result = run_command("this_command_does_not_exist_xyz123")
        assert result is None

    def test_timeout_returns_none(self):
        result = run_command("sleep 30")
        assert result is None


class TestGetSystemInfo:
    """Tests for get_system_info."""

    def test_returns_dict(self):
        info = get_system_info()
        assert isinstance(info, dict)

    def test_contains_expected_keys(self):
        info = get_system_info()
        expected_keys = ['hostname', 'platform', 'python_version', 'torch_version',
                         'cpu_count', 'cpu_count_logical', 'memory_gb']
        for key in expected_keys:
            assert key in info, f"Missing key: {key}"

    def test_memory_is_positive(self):
        info = get_system_info()
        assert info['memory_gb'] > 0

    def test_cpu_count_is_positive(self):
        info = get_system_info()
        assert info['cpu_count'] > 0 or info['cpu_count'] is None
        assert info['cpu_count_logical'] > 0


class TestEstimateCost:
    """Tests for estimate_cost."""

    def test_no_gpu(self):
        result = estimate_cost({"available": False})
        assert result is None

    def test_h100_cost(self):
        gpu_info = {
            "available": True,
            "count": 8,
            "names": ["NVIDIA H100 80GB HBM3"],
            "memory_gb": [80.0] * 8,
        }
        result = estimate_cost(gpu_info, runtime_hours=2.0)
        assert result is not None
        assert result["hourly_rate"] == 3.00 * 8
        assert result["estimated_total"] == 3.00 * 8 * 2.0

    def test_a100_cost(self):
        gpu_info = {
            "available": True,
            "count": 1,
            "names": ["NVIDIA A100"],
            "memory_gb": [80.0],
        }
        result = estimate_cost(gpu_info)
        assert result is not None
        assert result["hourly_rate"] == 1.79
        assert result["estimated_total"] is None

    def test_unknown_gpu_uses_default(self):
        gpu_info = {
            "available": True,
            "count": 2,
            "names": ["UnknownGPU"],
            "memory_gb": [16.0, 16.0],
        }
        result = estimate_cost(gpu_info, runtime_hours=1.0)
        assert result is not None
        assert result["hourly_rate"] == 2.0 * 2


class TestSlugify:
    """Tests for slugify."""

    def test_basic(self):
        assert slugify("Hello World") == "hello-world"

    def test_already_lowercase(self):
        assert slugify("foo bar") == "foo-bar"

    def test_no_spaces(self):
        assert slugify("test") == "test"


class TestExtract:
    """Tests for extract key-value pairs from text sections."""

    def test_single_key(self):
        section = "- accuracy: 0.95\n- loss: 0.05"
        result = extract(section, "accuracy")
        assert result == {"accuracy": "0.95"}

    def test_multiple_keys(self):
        section = "- accuracy: 0.95\n- loss: 0.05\n- epoch: 10"
        result = extract(section, ["accuracy", "loss"])
        assert result == {"accuracy": "0.95", "loss": "0.05"}

    def test_missing_key(self):
        section = "- accuracy: 0.95"
        result = extract(section, "missing_key")
        assert result == {}


class TestExtractTimestamp:
    """Tests for extract_timestamp."""

    def test_valid_timestamp(self):
        content = "Run started: 2025-01-15 10:30:00\nother stuff"
        result = extract_timestamp(content, "Run started")
        assert result == datetime.datetime(2025, 1, 15, 10, 30, 0)

    def test_no_matching_prefix(self):
        content = "no match here"
        result = extract_timestamp(content, "Run started")
        assert result is None

    def test_malformed_timestamp(self):
        content = "Run started: not-a-date"
        result = extract_timestamp(content, "Run started")
        assert result is None


class TestReport:
    """Tests for the Report class."""

    def test_init_creates_dir(self, tmp_path):
        report_dir = str(tmp_path / "report")
        report = Report(report_dir)
        assert os.path.isdir(report_dir)

    def test_log_creates_file(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Test Section", [{"key": "value"}])
        assert os.path.exists(path)
        assert path.endswith("test-section.md")

    def test_log_content(self, tmp_path):
        report = Report(str(tmp_path))
        report.log("My Section", [
            {"accuracy": 0.95, "epoch": 10},
            "Some extra text\n",
        ])
        content = open(tmp_path / "my-section.md").read()
        assert "## My Section" in content
        assert "accuracy: 0.9500" in content
        assert "epoch: 10" in content
        assert "Some extra text" in content

    def test_log_skips_falsy(self, tmp_path):
        report = Report(str(tmp_path))
        report.log("Section", [None, {}, {"key": "val"}])
        content = open(tmp_path / "section.md").read()
        assert "key: val" in content

    def test_log_formats_large_int(self, tmp_path):
        report = Report(str(tmp_path))
        report.log("Section", [{"tokens": 100000}])
        content = open(tmp_path / "section.md").read()
        assert "100,000" in content

    def test_generate_creates_report(self, tmp_path):
        report = Report(str(tmp_path))
        # Use a section name that maps to an EXPECTED_FILES entry
        report.log("Base Model Training", ["- loss: 0.5\n"])
        report.generate()
        report_file = tmp_path / "report.md"
        assert report_file.exists()
        content = report_file.read_text()
        assert "Base Model Training" in content

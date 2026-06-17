"""
Tests for nanochat/execution.py - sandboxed code execution utilities.

Run: python -m pytest tests/test_execution.py -v
"""

import pytest
from nanochat.execution import (
    ExecutionResult,
    execute_code,
    WriteOnlyStringIO,
    chdir,
)


class TestExecutionResult:
    """Tests for the ExecutionResult dataclass."""

    def test_repr_success(self):
        r = ExecutionResult(success=True, stdout="hello\n", stderr="")
        s = repr(r)
        assert "success=True" in s
        assert "hello" in s

    def test_repr_timeout(self):
        r = ExecutionResult(success=False, stdout="", stderr="", timeout=True, error="Timed out")
        s = repr(r)
        assert "timeout=True" in s
        assert "Timed out" in s

    def test_repr_memory_exceeded(self):
        r = ExecutionResult(success=False, stdout="", stderr="", memory_exceeded=True)
        s = repr(r)
        assert "memory_exceeded=True" in s

    def test_repr_minimal(self):
        r = ExecutionResult(success=False, stdout="", stderr="")
        s = repr(r)
        assert "success=False" in s
        assert "timeout" not in s
        assert "memory_exceeded" not in s


class TestWriteOnlyStringIO:
    """Tests for WriteOnlyStringIO that blocks reads."""

    def test_write_succeeds(self):
        sio = WriteOnlyStringIO()
        sio.write("hello")
        # getvalue still works (inherited from StringIO)
        assert sio.getvalue() == "hello"

    def test_read_raises(self):
        sio = WriteOnlyStringIO()
        sio.write("data")
        with pytest.raises(IOError):
            sio.read()

    def test_readline_raises(self):
        sio = WriteOnlyStringIO()
        with pytest.raises(IOError):
            sio.readline()

    def test_readlines_raises(self):
        sio = WriteOnlyStringIO()
        with pytest.raises(IOError):
            sio.readlines()

    def test_readable_returns_false(self):
        sio = WriteOnlyStringIO()
        assert sio.readable() is False


class TestChdir:
    """Tests for the chdir context manager."""

    def test_chdir_dot_is_noop(self):
        import os
        before = os.getcwd()
        with chdir("."):
            assert os.getcwd() == before
        assert os.getcwd() == before

    def test_chdir_changes_and_restores(self, tmp_path):
        import os
        before = os.getcwd()
        with chdir(str(tmp_path)):
            assert os.getcwd() == str(tmp_path)
        assert os.getcwd() == before


class TestExecuteCode:
    """Tests for the main execute_code function."""

    def test_simple_print(self):
        result = execute_code("print('hello world')")
        assert result.success is True
        assert result.stdout.strip() == "hello world"
        assert result.timeout is False

    def test_syntax_error(self):
        result = execute_code("def f(:")
        assert result.success is False
        assert result.error is not None
        assert "SyntaxError" in result.error

    def test_runtime_error(self):
        result = execute_code("1/0")
        assert result.success is False
        assert "ZeroDivisionError" in result.error

    def test_stderr_capture(self):
        result = execute_code("import sys; sys.stderr.write('warn\\n')")
        assert result.success is True
        assert "warn" in result.stderr

    def test_timeout(self):
        result = execute_code("import time; time.sleep(30)", timeout=1.0)
        assert result.success is False
        assert result.timeout is True

    def test_empty_code(self):
        result = execute_code("")
        assert result.success is True
        assert result.stdout == ""

    def test_multiline_code(self):
        code = "x = 2\ny = 3\nprint(x + y)"
        result = execute_code(code)
        assert result.success is True
        assert result.stdout.strip() == "5"

    def test_import_allowed(self):
        result = execute_code("import math; print(math.pi)")
        assert result.success is True
        assert "3.14" in result.stdout

    def test_name_error(self):
        result = execute_code("print(undefined_variable)")
        assert result.success is False
        assert "NameError" in result.error

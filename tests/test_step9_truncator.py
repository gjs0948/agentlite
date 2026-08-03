import json
import os
from tempfile import TemporaryDirectory

import pytest
from agentlite.context.truncator import ObservationTruncator, TruncationResult


class TestObservationTruncator:
    def test_no_truncation_needed(self):
        t = ObservationTruncator(max_lines=10, max_bytes=10000)
        result = t.truncate("test", "short output")
        assert not result.truncated
        assert result.preview == "short output"

    def test_head_truncation(self):
        t = ObservationTruncator(max_lines=3, direction="head")
        output = "line1\nline2\nline3\nline4\nline5"
        result = t.truncate("test", output)
        assert result.truncated
        assert "line1" in result.preview
        assert "line5" not in result.preview

    def test_tail_truncation(self):
        t = ObservationTruncator(max_lines=3, direction="tail")
        output = "line1\nline2\nline3\nline4\nline5"
        result = t.truncate("test", output)
        assert result.truncated
        assert "line1" not in result.preview
        assert "line5" in result.preview

    def test_head_tail_truncation(self):
        t = ObservationTruncator(max_lines=4, direction="head_tail")
        output = "A\nB\nC\nD\nE\nF\nG\nH"
        result = t.truncate("test", output)
        assert result.truncated
        assert "A" in result.preview
        assert "H" in result.preview
        assert "中间省略" in result.preview

    def test_byte_truncation(self):
        t = ObservationTruncator(max_lines=100, max_bytes=20)
        large = "x" * 500
        result = t.truncate("test", large)
        assert result.truncated
        assert len(result.preview.encode("utf-8")) <= 20

    def test_saves_full_output(self):
        with TemporaryDirectory() as tmp:
            t = ObservationTruncator(max_lines=2, output_dir=tmp)
            output = "A\nB\nC\nD\nE"
            result = t.truncate("tool_calc", output)
            assert result.truncated
            assert result.full_output_path is not None
            assert os.path.exists(result.full_output_path)
            with open(result.full_output_path) as f:
                saved = json.load(f)
                assert saved["tool_name"] == "tool_calc"
                assert saved["output"] == output

    def test_stats_accurate(self):
        t = ObservationTruncator(max_lines=2, direction="head")
        output = "A\nB\nC\nD"
        result = t.truncate("test", output)
        assert result.original_lines == 4
        assert result.kept_lines == 2

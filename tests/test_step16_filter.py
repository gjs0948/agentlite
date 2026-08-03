import pytest
from agentlite.tools.filter import ReadOnlyFilter, FullAccessFilter, CustomFilter


class TestToolFilter:
    def test_readonly_allows_read(self):
        f = ReadOnlyFilter()
        assert f.is_allowed("read")
        assert f.is_allowed("ReadTool")

    def test_readonly_denies_write(self):
        f = ReadOnlyFilter()
        assert not f.is_allowed("bash")
        assert not f.is_allowed("write")

    def test_fullaccess_allows_most(self):
        f = FullAccessFilter()
        assert f.is_allowed("read")
        assert f.is_allowed("calculator")
        assert f.is_allowed("get_weather")

    def test_fullaccess_denies_dangerous(self):
        f = FullAccessFilter()
        assert not f.is_allowed("bash")
        assert not f.is_allowed("BashTool")

    def test_custom_whitelist(self):
        f = CustomFilter(["read", "calculator"], mode="whitelist")
        assert f.is_allowed("read")
        assert f.is_allowed("calculator")
        assert not f.is_allowed("write")

    def test_custom_blacklist(self):
        f = CustomFilter(["bash", "write"], mode="blacklist")
        assert f.is_allowed("read")
        assert not f.is_allowed("bash")
        assert not f.is_allowed("write")

    def test_readonly_with_additional(self):
        f = ReadOnlyFilter(additional_allowed=["calculator"])
        assert f.is_allowed("calculator")
        assert not f.is_allowed("bash")

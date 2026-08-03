from tempfile import TemporaryDirectory
from pathlib import Path

import pytest
from agentlite.skills.loader import SkillLoader
from agentlite.tools.builtin.skill_tool import SkillTool


SKILL_MD = """---
name: pdf-processing
description: Process PDF files - extract text, merge, split pages
---

# PDF Processing

Use this skill when handling PDF files.

1. Extract text with `extract_text(path)`
2. Merge files with `merge(paths)`

$ARGUMENTS
"""


def make_skills_dir(tmp: str) -> str:
    root = Path(tmp)
    skill_dir = root / "pdf-processing"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(SKILL_MD, encoding="utf-8")
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "extract.py").write_text("# script", encoding="utf-8")
    return str(root)


class TestSkillLoader:
    def test_scan_metadata(self):
        with TemporaryDirectory() as tmp:
            loader = SkillLoader(skills_dir=make_skills_dir(tmp))
            assert "pdf-processing" in loader.list_skills()
            assert "Process PDF files" in loader.get_descriptions()

    def test_lazy_body_load(self):
        with TemporaryDirectory() as tmp:
            loader = SkillLoader(skills_dir=make_skills_dir(tmp))
            assert not loader.skills_cache  # body not loaded yet
            skill = loader.get_skill("pdf-processing")
            assert skill is not None
            assert "# PDF Processing" in skill.body
            assert loader.skills_cache  # now cached

    def test_missing_skill(self):
        with TemporaryDirectory() as tmp:
            loader = SkillLoader(skills_dir=make_skills_dir(tmp))
            assert loader.get_skill("nope") is None

    def test_resource_hint(self):
        with TemporaryDirectory() as tmp:
            loader = SkillLoader(skills_dir=make_skills_dir(tmp))
            hint = loader.get_resource_hint("pdf-processing")
            assert "scripts" in hint
            assert "extract.py" in hint


class TestSkillTool:
    def test_load_skill(self):
        with TemporaryDirectory() as tmp:
            loader = SkillLoader(skills_dir=make_skills_dir(tmp))
            tool = SkillTool(skill_loader=loader)
            resp = tool.execute(skill="pdf-processing")
            assert resp.is_success
            assert "<skill-loaded" in resp.text

    def test_missing_skill_error(self):
        with TemporaryDirectory() as tmp:
            loader = SkillLoader(skills_dir=make_skills_dir(tmp))
            tool = SkillTool(skill_loader=loader)
            resp = tool.execute(skill="unknown")
            assert resp.is_error
            assert resp.error_info["code"] == "SKILL_NOT_FOUND"

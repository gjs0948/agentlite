from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Skill:
    name: str
    description: str
    body: str
    path: Path
    dir: Path


class SkillLoader:
    """Progressive disclosure knowledge system.

    Layer 1 (metadata): scan SKILL.md frontmatter at startup (~100 tokens each).
    Layer 2 (body):     load full SKILL.md body on demand (~2000+ tokens).
    Layer 3 (resources): list scripts/examples/references dirs as hints only.
    """

    def __init__(self, skills_dir: str = "skills") -> None:
        self.skills_dir = Path(skills_dir)
        self.metadata_cache: dict[str, dict[str, str]] = {}
        self.skills_cache: dict[str, Skill] = {}
        self._scan_skills()

    def _scan_skills(self) -> None:
        if not self.skills_dir.exists():
            return
        for skill_dir in self.skills_dir.iterdir():
            sk = skill_dir / "SKILL.md"
            if not sk.exists():
                continue
            meta = self._parse_frontmatter_only(sk.read_text(encoding="utf-8"))
            if meta:
                self.metadata_cache[meta["name"]] = meta

    @staticmethod
    def _parse_frontmatter_only(content: str) -> dict[str, str] | None:
        match = re.match(r"^---\s*\n(.*?)\n---\s*\n", content, re.DOTALL)
        if not match:
            return None
        metadata: dict[str, str] = {}
        for line in match.group(1).splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                metadata[key.strip()] = value.strip()
        if "name" not in metadata or "description" not in metadata:
            return None
        return metadata

    def get_descriptions(self) -> str:
        if not self.metadata_cache:
            return "(no skills available)"
        return "\n".join(
            f"- {name}: {meta['description']}"
            for name, meta in self.metadata_cache.items()
        )

    def get_skill(self, name: str) -> Skill | None:
        if name in self.skills_cache:
            return self.skills_cache[name]
        meta = self.metadata_cache.get(name)
        if meta is None:
            return None
        skill_path = self.skills_dir / name / "SKILL.md"
        content = skill_path.read_text(encoding="utf-8")
        match = re.match(r"^---\s*\n.*?\n---\s*\n(.*)$", content, re.DOTALL)
        body = match.group(1) if match else content
        skill = Skill(
            name=name,
            description=meta["description"],
            body=body,
            path=skill_path,
            dir=self.skills_dir / name,
        )
        self.skills_cache[name] = skill
        return skill

    def list_skills(self) -> list[str]:
        return sorted(self.metadata_cache.keys())

    def reload(self) -> None:
        self.metadata_cache.clear()
        self.skills_cache.clear()
        self._scan_skills()

    def get_resource_hint(self, name: str, max_files: int = 5) -> str:
        skill = self.get_skill(name)
        if skill is None:
            return ""
        lines: list[str] = []
        for sub in ("scripts", "examples", "references"):
            sub_dir = skill.dir / sub
            if sub_dir.exists():
                files = sorted(p.name for p in sub_dir.iterdir())[:max_files]
                if files:
                    lines.append(f"{sub}: {', '.join(files)}")
        return "\n".join(lines)

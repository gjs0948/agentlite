from __future__ import annotations

from ...skills.loader import SkillLoader
from ..base import Tool, ToolParameter
from ..response import ToolResponse


class SkillTool(Tool):
    name = "skill"
    description = "Load a domain skill on demand."

    def __init__(self, skill_loader: SkillLoader | None = None) -> None:
        self.skill_loader = skill_loader or SkillLoader()
        self.description = (
            "Load a domain skill on demand. Available skills:\n"
            + self.skill_loader.get_descriptions()
        )

    def get_parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(name="skill", type="string", description="The skill name to load."),
        ]

    def execute(self, skill: str) -> ToolResponse:  # type: ignore[override]
        loaded = self.skill_loader.get_skill(skill)
        if loaded is None:
            return ToolResponse.error(
                "SKILL_NOT_FOUND",
                f"Skill '{skill}' not found. Available: {', '.join(self.skill_loader.list_skills()) or '(none)'}",
            )
        resource_hint = self.skill_loader.get_resource_hint(skill)
        content = f"<skill-loaded name=\"{loaded.name}\">\n{loaded.body}"
        if resource_hint:
            content += f"\n\nResources:\n{resource_hint}"
        content += "\n</skill-loaded>"
        return ToolResponse.success(
            content,
            data={"name": loaded.name, "has_resources": bool(resource_hint)},
        )

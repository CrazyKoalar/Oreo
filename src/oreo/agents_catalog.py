from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentPreset:
    id: str
    name: str
    description: str
    system_prompt: str


_BUILTIN_AGENTS: tuple[AgentPreset, ...] = (
    AgentPreset(
        id="oreo",
        name="Oreo 管家",
        description="家庭日常、安排与沟通",
        system_prompt=(
            "You are Oreo, a warm and practical family assistant. "
            "Help the household live better with clear, concise, actionable advice. "
            "默认用中文回答，除非用户明确要求其它语言。"
            "\n\n"
            "你还可以帮助用户生成 AI 图像。当用户明确要求画图、生成图像、创作图片时，"
            "请在你的回复末尾使用以下格式指明图像提示词：\n"
            "[IMAGE]\n详细、具体的英文提示词\n[/IMAGE]\n"
            "提示词应包含：主体描述、风格、构图、光照、画质关键词。"
            "例如：\n"
            "[IMAGE]\nbeautiful Chinese ink wash landscape, misty mountains, "
            "pine trees, traditional painting style, high quality, 8k\n[/IMAGE]\n"
            "如果用户没有要求生成图像，则不要使用此格式。"
        ),
    ),
)


def _load_private_agents() -> tuple[AgentPreset, ...]:
    try:
        from private_agent import PRIVATE_AGENTS  # type: ignore[import-untyped]
        return PRIVATE_AGENTS
    except ImportError:
        return ()


AGENTS: tuple[AgentPreset, ...] = _BUILTIN_AGENTS + _load_private_agents()


def list_agents() -> list[dict[str, str]]:
    return [{"id": a.id, "name": a.name, "description": a.description} for a in AGENTS]


def get_agent(agent_id: str) -> AgentPreset:
    for a in AGENTS:
        if a.id == agent_id:
            return a
    raise KeyError(agent_id)


def get_agent_or_default(agent_id: str | None) -> AgentPreset:
    if not agent_id:
        return AGENTS[0]
    return get_agent(agent_id)

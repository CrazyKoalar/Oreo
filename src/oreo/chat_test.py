from src.oreo.agents_catalog import get_agent
from src.oreo.chat_llm import chat_completion_once


def chat_test(message: str):
    agent = get_agent("oreo")
    return chat_completion_once(
        [
            {"role": "system", "content": agent.system_prompt},
            {"role": "user", "content": message},
        ],
    )

from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# OpenAI-compatible API (Ollama: http://127.0.0.1:11434/v1 ; Docker→宿主机: http://host.docker.internal:11434/v1)
api_key = os.getenv("API_KEY", "ollama")
end_point = os.getenv("END_POINT", "http://127.0.0.1:11434/v1")
chat_model = os.getenv("OREO_CHAT_MODEL", os.getenv("CHAT_MODEL", "llama3.2"))

client = OpenAI(api_key=api_key, base_url=end_point)

from src.oreo.resources import client


def chat_test(message: str):
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "You are Oreo, a family assistant who can help us live better."},
            {"role": "user", "content": message,}])
    return response
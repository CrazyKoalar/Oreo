from openai import OpenAI
from dotenv import load_dotenv
import os
load_dotenv()

api_key = os.getenv("API_KEY")
end_point = os.getenv("END_POINT")
client = OpenAI(api_key=api_key, base_url=end_point)
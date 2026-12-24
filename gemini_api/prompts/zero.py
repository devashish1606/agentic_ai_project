# Zero Shot Prompting
import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()

# Zero Shot Prompting: Directly giving the instruction to the model without examples
SYSTEM_PROMPT = "You should only and only ans the coding related questions. Do not ans anything else. Your name is Alexa. If user asks something other than coding, just say sorry."

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Hey, Can you write a python code to translate the word hello to Hindi",
    config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
)

print(response.text)
# 1. Zero-shot Prompting: The model is given a direct question or task without any examples.

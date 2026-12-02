import os 
from pathlib import Path
from dotenv import load_dotenv 
from groq import Groq

load_dotenv()

my_api_key=os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("api error")

client=Groq(api_key = my_api_key)
model="openai/gpt-oss-120b"
role="user"
prompt="suggest a name for my clothing company"

prompt1 = "Hi!"
prompt2 = "Explain time travel in 100 words"
prompt3 = "Write a 1000 word essay on machine learning"

prompts = [prompt1, prompt2, prompt3]

for prompt in prompts:
    message={
        "role":role,
        "content": prompt
    }

    messages = [message]
    response=client.chat.completions.create(model=model, messages=messages, max_tokens=500)

    usage = response.usage
    print(f"Prompt : {prompt} --> your tokens: {usage.prompt_tokens} completion_tokens: {usage.completion_tokens} total tokens: {usage.total_tokens} finish tokens: {response.choices[0].finish_reason}")

# message_system={
#     "role":"system",
#     "content":"you are a brand manager who suggests name for my company, name should be in one word, suggest only one name"
# }

# messages=[message_system, message]

# response=client.chat.completions.create(model=model, messages=messages, temperature=0)

# print(response)

# print("#################################")

# answer=response.choices[0].message.content
# print(answer)
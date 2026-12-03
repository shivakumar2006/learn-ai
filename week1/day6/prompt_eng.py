import os 
from pathlib import Path 
from groq import Groq 
from dotenv import load_dotenv 

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("api is not found")

client = Groq(api_key=my_api_key)
model="openai/gpt-oss-120b"

def llm_ans(prompt):
    message = {
        "role": "user",
        "content": prompt
    }
    messages = [message]
    response = client.chat.completions.create(model=model, messages=messages)
    answer = response.choices[0].message.content 
    return answer

bad_prompt = """
#ROLE:
you are a support assistant at a mobile/laptop company,

#Task:
you have to classify the issue in a category

#CONSTRAINT
you have to classify the issue in one of three categories namely billing, technical and return

#OUTPUT FORMAT 
your answer should be in one word only, The one word should be one of the categories, given in contriants

#EXAMPLE
for instance if a user complain says he wants a refund then the category is return

#FALLBACk
if the issue is unrealted to any of the categories mentioned in constraints then the answer should be other

this is a user complaint:
My laptop is not working
"""

print(llm_ans(bad_prompt))

import os 
from pathlib import Path 
from dotenv import load_dotenv 
from groq import Groq 

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("not found")

client = Groq(api_key=my_api_key)
model="openai/gpt-oss-120b"

knowledge_base = {
    "age": "the age of shiva is 20",
    "net worth": "the net worth of shiva is 20000000"
}

def retrieve(question):
    question = question.lower()
    if "age" in question:
        return knowledge_base["age"]
    elif "net worth" in question:
        return knowledge_base["net worth"]
    else:
        return None

def ask_llm(question):
    context = retrieve(question)
    if context is None:
        return "sorry, i don't have this information"

    system_prompt = f"""answer in one line only, answer only based on this context and do not hallucinate. Context: {context}"""

    system_message = {
        "role": "system",
        "content": system_prompt
    }

    message = {
        "role": "user",
        "content": question
    }

    messages = [system_message, message]
    response = client.chat.completions.create(model=model, messages=messages)
    answer = response.choices[0].message.content
    return answer

question = "what is shiva net worth?"

agent = ask_llm(question)
print(agent)
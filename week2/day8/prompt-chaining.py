import os 
from time import sleep
from pathlib import Path 
from groq import Groq 
from dotenv import load_dotenv 

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("not found")

client = Groq(api_key=my_api_key)
model="openai/gpt-oss-120b"

JD="""
We are hiring a Backend Python Developer 

Requirements:
- Strong Python 
- FastAPI or Django 
- PostgreSQL
- Docker 
- AWS 
- REST APIs 
- Git
- 2+ years of experience 
"""
RESUME = """
Name: Shiva 

Experience: 
3 years as a software developer 

Skills: 
Python, FastAPI, MySQL, Docker, REST APIs, Git

Projects: 
Build a food delivery platform using FastAPI and MySQL

Deployed application using Docker
"""

def ask_llm(system_prompt, user_prompt):
    sys_msg = {
        "role": "system",
        "content": system_prompt 
    }

    user_msg = {
        "role": "user",
        "content": user_prompt
    }

    messages = [sys_msg, user_msg]
    response = client.chat.completions.create(model=model, messages=messages)
    answer = response.choices[0].message.content
    return answer

def step1_res_extract():
    # extract skills from resume 
    system_prompt = """
    you are a professional HR assistant, extract the skills from the candidate resume provided.
    Only return the skills no other information. Do not invent any skills by yourself
    """

    user_prompt = f"""
    Extract the skills from this resume 
    {RESUME}
    """

    return ask_llm(system_prompt, user_prompt)

def step2_jd_extract():
    # extract skills from resume 
    system_prompt = """
    you are a professional HR assistant, extract the skills from the candidate resume provided.
    Only return the skills no other information. Do not invent any skills by yourself
    """

    user_prompt = f"""
    Extract the skills from this JD 
    {JD}
    """

    return ask_llm(system_prompt, user_prompt)

def step3_match(candidate, jd):
    system_prompt = """
    you are a professional HR assistant, compare the skills of candidate and the skills required in the JD and 
    produce a final score between 1 and 100 and also produce a short verdict, 
    whether the candidate is a good for for this role.
    """

    user_prompt = f"""
    compare and match the skills
    JD:
    {jd}
    Candidate:
    {candidate}
    """

    return ask_llm(system_prompt, user_prompt)

candidate = step1_res_extract()
sleep(2)
jd = step2_jd_extract()
sleep(2)
score = step3_match(candidate, jd)
print(score)
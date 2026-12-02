import os 
from pathlib import Path
from dotenv import load_dotenv 
from groq import Groq
from pydantic import BaseModel

load_dotenv()

class Ticket(BaseModel):
    name: str
    email: str
    issue: str

schema = Ticket.model_json_schema()

response_format = {
    "type": "json_object"
}

system_prompt = f"""Extract the personal information from the ticket strictly based on this schema and give a json output. {schema}"""

message_system = {
    "role": "system",
    "content": system_prompt
}

my_api_key=os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("api error")

client=Groq(api_key = my_api_key)
model="openai/gpt-oss-120b"
role="user"
text = "Hello my name is Shiva, i have an IPhone which is not working at all, my address is ggn, my email is abs@gmail.com, my contact number is 898889"
prompt=f"""This is a customer ticket, please extract the personal infotmation from this. {text}"""
message={
    "role":role,
    "content": prompt
}
messages=[message_system, message]

response=client.chat.completions.create(model=model, messages=messages, response_format=response_format)

print(response)

print("#################################")

answer=response.choices[0].message.content
print(answer)

# how we read this 
import json 
raw_json = answer 
data_file = json.loads(raw_json)
ticket = Ticket(**data_file)

print(ticket.name)
print(ticket.email)
print(ticket.issue)
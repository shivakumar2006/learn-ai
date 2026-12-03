import os 
import re
from pathlib import Path 
from time import sleep
from groq import Groq 
from dotenv import load_dotenv 

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("not found")

client = Groq(api_key = my_api_key)
model="openai/gpt-oss-120b"

# tools
def get_product_price(product):
    if product == "iPhone 17":
        return 1000
    elif product == "iPhone 15":
        return 500
    else: 
        return 0

def calculator(expression):
    try: 
        return eval(expression)
    except:
        return "calc error!"

tools = {
    "get_product_price": get_product_price,
    "calculator": calculator 
}

system_prompt = """
you are a shopping assistant 

you have these tools:

get_product_price(product)
calculator(expression)

IMPORTANT:
Call tools exactly like these examples:

Action: get_product_price("iPhone 17")
Action: calculator("5000 - 1000")

Never write:
calculator(expression="5000 - 1000")
Follow these rules: 

1. Decide what you need to do next 
2. Call only one tool at a time 
3. After writing an action stop immediately 
4. Never guess and invent a tool result 
5. Wait until you receive an observation 
6. Then decide your next action 
7. When the task is complete, give the final answer

Format: 

Thought: What you need to do 
Action: tool_name(argument)

When finished: 
Final answer: your answer
"""
def run_agent(question):
    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": question 
        }
    ]

    for step in range(5):
        print("\n-----------------")
        print("Step", step + 1)
        print("-------------------")

        response = client.chat.completions.create(model=model, messages=messages, temperature=0)

        answer = response.choices[0].message.content

        print(answer)

        # agent has finished 
        if "Final Answer:" in answer: 
            break 

        # find the action 
        match = re.search(
            r"Action:\s*(\w+)\((.*?)\)",
            answer
        )

        if match:
            tool_name = match.group(1)
            tool_input = match.group(2).strip()
        
            if tool_name in tools:
                tool = tools[tool_name]
        
                # Convert string argument into Python value
                if tool_name == "get_product_price":
                    argument = tool_input.strip('"').strip("'")
        
                elif tool_name == "calculator":
                    argument = tool_input.strip('"').strip("'")
        
                observation = tool(argument)
        
            else:
                observation = "tool not found"
        
            print("observation:", observation)
        
            messages.append({
                "role": "assistant",
                "content": answer
            })
        
            messages.append({
                "role": "user",
                "content": "Observation: " + str(observation)
            })

prompt = """
I have 5000 rupees. What is the price of an iPhone 17?
and how much money will i have left.
"""

run_agent(prompt)
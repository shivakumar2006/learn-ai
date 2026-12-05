import os 
from pathlib import Path 
from dotenv import load_dotenv 
from groq import Groq 
import numpy as np 
from sentence_transformers import SentenceTransformer

load_dotenv()

model = SentenceTransformer("all-MiniLM-L6-v2") #384

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("not found")

client = Groq(api_key = my_api_key)
groq_model="openai/gpt-oss-120b"

documents = [
    "Employees receive 24 days of paid leave every year.",

    "Employees work from office on Tuesday, Wednesday and Thrusday.",

    "Monday and Friday are optional work-from-home days.",

    "Employee received Rs. 3000 per month for gym reimbursement.",

    "Employee can claim Rs. 2000 per month for home internet.",

    "Employee have 90 day notice period"
]

document_embeddings = model.encode(documents)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(query_embeddings):
    scores = []
    for i, document_embedding in enumerate(document_embeddings):
        score = cosine_similarity(query_embeddings, document_embedding)
        scores.append((score, documents[i]))
    scores.sort(reverse=True)
    return scores[0]

def ask_llm(question, context):
    system_prompt = f"""answer in one line only, answer only based on this context, do not hallucinate. Context: {context}"""
    system_message = {
        "role": "user",
        "content": system_prompt 
    }
    message = {
        "role": "user",
        "content": question 
    }

    messages = [system_message, message]
    response = client.chat.completions.create(model=groq_model, messages=messages)
    answer = response.choices[0].message.content 
    return answer

query = "How many days i can work from office and on which days"
query_embeddings = model.encode(query)
score, context = retrieve(query_embeddings)
answer = ask_llm(query, context)
print(answer)



# import os
# from pathlib import Path 
# from dotenv import load_dotenv
# from groq import Groq 
# import numpy as np 
# from sentence_transformers import SentenceTransformer

# load_dotenv()

# model = SentenceTransformer("all-MiniLM-L6-v2") #384

# my_api_key = os.getenv("GROQ_API_KEY")
# if not my_api_key:
#     raise ValueError("not found")

# client = Groq(api_key = my_api_key)
# groq_model="openai/gpt-oss-120b"

# # knowledge base
# documents = [
#     "Employees receive 24 days of paid leave every year.",

#     "Employees work from office on Tuesday, Wednesday and Thrusday.",

#     "Monday and Friday are optional work-from-home days.",

#     "Employee received Rs. 3000 per month for gym reimbursement.",

#     "Employee can claim Rs. 2000 per month for home internet.",

#     "Employee have 90 day notice period"
# ] # it convert this document into an array 

# document_embeddings = model.encode(documents)

# def cosine_similarity(a, b):
#     return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# def retrieve(query_embeddings):
#     scores = []
#     for i, document_embedding in enumerate(document_embeddings):
#         score = cosine_similarity(query_embeddings, document_embedding)
#         scores.append((score, documents[i]))
#     scores.sort(reverse=True)
#     return scores[0]

# def ask_llm(question, context):
#     system_prompt = f"""answer in one line only, Answer only based on this context. do not hallucinate. Content: {context}"""
#     system_message = {
#         "role": "system",
#         "content": system_prompt
#     }

#     message = {
#         "role": "user",
#         "content": question
#     }

#     messages = [system_message, message]
#     response = client.chat.completions.create(model=groq_model, messages=messages)
#     answer = response.choices[0].message.content
#     return answer

# query = "How much vacation do i get?"
# query_embeddings = model.encode(query)
# score, context = retrieve(query_embeddings)
# answer = ask_llm(query, context)
# print(answer)


# # in this we have documents where we convert our documents into an array, then
# # we find a score of every element in the array using embeddings 
# # then we find the answer of our query help of our rag + embeddings system

# # Same Embedding Model
# # Query vector: 384 dimensions


# # Cosine Similarity
# # Query vector vs all document vectors

# # Best Match
# # Employees receive 24 days of paid leave every year.


# # LLM + Retrieved Context
# # 24 days!
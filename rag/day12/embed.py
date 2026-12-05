import os 
from pathlib import Path 
from dotenv import python_dotenv
from groq import Groq 
import numpy as np 
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2") # length of this model is 384 vectors, higher length of vector means better performance
text = "Machine learning is fun!"

embedding = model.encode(text)
print(embedding.shape)
print(embedding)
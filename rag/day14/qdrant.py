import os 
from dotenv import load_dotenv 
from groq import Groq 
from qdrant_client import QdrantClient 
from qdrant_client.models import Distance, VectorParams, PointStruct 
from sentence_transformers import SentenceTransformer

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = QdrantClient(url = QDRANT_URL, api_key = QDRANT_API_KEY)
print("Connected to qdrant cloud")

COLLECTION_NAME = "knowledge"
EMBEDDING_SIZE = 384

if client.collection_exists(COLLECTION_NAME):
    print(f"deleting existing collection : {COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)

client.create_collection(
    collection_name = COLLECTION_NAME,
    vectors_config = VectorParams(
        size = EMBEDDING_SIZE,
        distance = Distance.COSINE
    )
)

print(f"create collection: {COLLECTION_NAME}")
print(f"vector size: {EMBEDDING_SIZE}")
print("Distance : COSINE")

# load txt 
with open("knowledge.txt", "r", encoding="utf-8") as f:
    documents = [
        line.strip()
        for line in f
        if line.strip()
    ]

print(f"loaded {len(documents)} documents")

# here in this step load the embedding model
print("load embedding model")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("embdding model is ready")

embeddings = model.encode(documents)

print(f"generated {len(documents)} embeddings")
print(f"size {len(documents[0])} embeddings")

# now at this point we create qdrant points 
points = []

for i, embedding in enumerate(documents):
    point = PointStruct(
        id = id + 1,
        vector = embedding.tolist(),
        payload = {"text": documents[i]}
    )
    points.append(point)

# upload our embedding into qdrant 
client.upsert(
    collection_name = COLLECTION_NAME,
    points = points 
)

print(f"upload {len(points)} documents to qdrant")

# search to qdrant 
def search(query, top_k=3):
    query_vector = model.encode(query).tolist()

    results = client.query_points(
        collection_name = COLLECTION_NAME,
        query = query_vector,
        limit = top_k,
        with_payload = True
    ).points

    return results

# this is just a test search 
query = "how many vacations do i get ?"
results = search(query, top_k=3)

for result in results:
    print(f"result score {result.score: .3f}")
    print(result.payload["text"])
    print()

groq_client = Groq(api_key=GROQ_API_KEY)
groq_model = "openai/gpt-oss-120b"

def ask_llm(question, context):
    prompt = f"""
    answer the question using only the information provided below.

    Context: {context}

    Questions: {question}

    If the answer is not present in the context, say:
    "I don't know based on the provided information."
    """

    messages = [
        {
            "role": "user",
            "context": prompt
        }
    ]

    response = groq_client.chat.completions.create(model=groq_model, messages = messages)

    answer = response.choices[0].message.content
    return answer

# complete rag pipeline 
question = "How many days i can work from office and on which days"
results = search(question, top_k=3)

# extract text from search result 
context = "\n".join(
    result.payload["text"]
    for result in results 
)

answer = ask_llm(question, context)
print("\nFinal answer")
print(answer)




# import os 
# from dotenv import load_dotenv 
# from groq import Groq 
# from qdrant_client import QdrantClient 
# from qdrant_client.models import Distance, VectorParams, PointStruct
# from sentence_transformers import SentenceTransformer 

# load_dotenv()

# QDRANT_URL = os.getenv("QDRANT_URL")
# QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
# GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# client = QdrantClient(url = QDRANT_URL, api_key = QDRANT_API_KEY)

# print("connected to qdrant cloud")

# COLLECTION_NAME = "knowledge"
# EMBEDDING_SIZE = 384

# if client.collection_exists(COLLECTION_NAME):
#     print(f"deleteing existing collection: {COLLECTION_NAME}")
#     client.delete_collection(COLLECTION_NAME)

# client.create_collection(
#     collection_name = COLLECTION_NAME,
#     vectors_config = VectorParams(
#         size = EMBEDDING_SIZE,
#         distance = Distance.COSINE
#     )
# )

# print(f"create collection: {COLLECTION_NAME}")
# print(f"vector size: {EMBEDDING_SIZE}")
# print("Distance : COSINE")

# # load txt...
# with open("knowledge.txt", "r", encoding = "utf-8") as f:
#     documents = [
#         line.strip()
#         for line in f 
#         if line.strip()
#     ]

# print(f"loaded {len(documents)} documents")

# # load model 
# print("load embedding model")

# model = SentenceTransformer("all-MiniLM-L6-v2")
# print("embedding model is ready")

# embeddings = model.encode(documents)

# print(f"generated {len(documents)} embeddings")
# print(f"size {len(documents[0])} embedding")

# # create qdrants points 
# points = []

# for i, embedding in enumerate(embeddings):
#     point = PointStruct(
#         id = i + 1,
#         vector = embedding.tolist(),
#         payload = {
#             "text": documents[i]
#         }
#     )
#     points.append(point)

# # upload to qdrant 
# client.upsert(
#     collection_name = COLLECTION_NAME,
#     points = points 
# )

# print(f"upload {len(points)} document to qdrant")

# # search in qdrant 
# def search(query, top_k=3):
#     query_vector = model.encode(query).tolist()

#     results = client.query_points(
#         collection_name = COLLECTION_NAME,
#         query = query_vector,
#         limit = top_k,
#         with_payload = True
#     ).points

#     return results

# query = "how many vacations do i get?"
# results = search(query, top_k=3)

# print("\nSearch results:") 

# for result in results:
#     print(f"Score {result.score: .3f}")
#     print(result.payload["text"])
#     print()

# groq_client = Groq(api_key = GROQ_API_KEY)
# groq_model = "openai/gpt-oss-120b"

# def ask_llm(question, context):
#     prompt = f"""
#     answer the question using only the information provided below.

#     Context: {context}

#     Questions: {question}

#     If the answer is not present in the context, say:
#     "I don't know based on the provided information."
#     """

#     response = groq_client.chat.completions.create(
#         model = groq_model, 
#         messages = [
#             {
#                 "role": "user",
#                 "content": prompt 
#             }
#         ]
#     )

#     answer = response.choices[0].message.content
#     return answer

# # complete rag pipeline
# question = "How many days i can work from office and on which days"

# results = search(question, top_k=3)

# # extract text from search results 
# context = "\n".join(
#     result.payload["text"]
#     for result in results
# )

# answer = ask_llm(question, context)
# print("\nFinal answer")
# print(answer)



# import os 
# from dotenv import load_dotenv
# from groq import Groq 
# from qdrant_client import QdrantClient 
# from qdrant_client.models import Distance, VectorParams, PointStruct
# from sentence_transformers import SentenceTransformer

# load_dotenv()

# QDRANT_URL = os.getenv("QDRANT_URL")
# QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
# GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# client = QdrantClient(url = QDRANT_URL, api_key = QDRANT_API_KEY)

# print("Connected to Qdrant cloud")

# # create qdrant collection 
# COLLECTION_NAME = "knowledge"
# EMBEDDING_SIZE = 384

# # delete collection if it already exits 
# if client.collection_exists(COLLECTION_NAME):
#     print(f"deleting existing collection : {COLLECTION_NAME}")
#     client.delete_collection(COLLECTION_NAME)

# # now create new collection 
# client.create_collection(
#     collection_name = COLLECTION_NAME,
#     vectors_config = VectorParams(
#         size=EMBEDDING_SIZE, 
#         distance=Distance.COSINE
#     )
# )

# print(f"create collection : {COLLECTION_NAME}")
# print(f"Vector size : {EMBEDDING_SIZE}")
# print("Distance : COSINE")

# # load knowledge.txt 
# with open("knowledge.txt", "r", encoding = "utf-8") as f:
#     documents = [
#         line.strip()
#         for line in f 
#         if line.strip()
#     ]
# # it covert our txt file into array [line1, line2, line3, .....]
# print(f"loaded {len(documents)} documents")

# # create embeddings 
# print("load embedding model...")

# model = SentenceTransformer("all-MiniLM-L6-v2") # it produces 384 size vector
# print("embedding model is ready")

# embeddings = model.encode(documents)

# print(f"generated {len(embeddings)} embeddings")
# print(f"embedding size {len(embeddings[0])}")


# # Create Qdrant points 
# points = []

# for i, embedding in enumerate(embeddings):
#     point = PointStruct(
#         id = i + 1,
#         vector = embedding.tolist(),
#         payload = {
#             "text": documents[i]
#         }
#     )
#     points.append(point)

# # upload to qdrant 
# client.upsert( # it means upload + insert into qdrant
#     collection_name = COLLECTION_NAME,
#     points = points
# ) 
# # If the point ID doesn't exist, Qdrant inserts it.
# # If the point ID already exists, Qdrant overwrites that point.

# print(f"upload {len(points)} documents to qdrants")

# # search in qdrant (retrieval)
# def search(query, top_k=3):
#     # convert the query or question into an embedding 
#     query_vector = model.encode(query).tolist()

#     # search qdrant for similar vectors 
#     results = client.query_points( # return 3 points which is kind of same to the result
#         collection_name = COLLECTION_NAME,
#         query = query_vector,
#         limit = top_k,
#         with_payload = True,
#     ).points

#     return results

# # test search
# query = "how many vacations do i get?"

# results = search(query, top_k=3)

# print("\nSearch results:")

# for result in results:
#     print(f"Score: {result.score: .3f}")
#     print(result.payload["text"])
#     print()


# # connect to groq 
# groq_client = Groq(api_key=GROQ_API_KEY)
# groq_model = "openai/gpt-oss-120b"

# # ask the llm 
# def ask_llm(question, context):
#     prompt = f"""
#     answer the question using only the information provided below.

#     Context: {context}

#     Questions: {question}

#     If the answer is not present in the context, say:
#     "I don't know based on the provided information."
# """

#     response = groq_client.chat.completions.create(
#         model = groq_model, 
#         messages = [
#             {
#                 "role": "user",
#                 "content": prompt
#             }
#         ]
#     )

#     answer = response.choices[0].message.content
#     return answer


# # Complete RAG pipeline
# question = "How many vacation days do i get?"

# results = search(question, top_k=3)

# # Extract text from search results 
# context = "\n".join(
#     result.payload["text"]
#     for result in results
# )

# answer = ask_llm(question, context)

# print("\nFinal answer")
# print(answer)
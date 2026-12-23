import os 
import json
from groq import Groq 
from dotenv import load_dotenv
from qdrant_client import QdrantClient 
from sentence_transformers import SentenceTransformer
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, MatchAny, PayloadSchemaType

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = QdrantClient(url = QDRANT_URL, api_key = QDRANT_API_KEY)
print("Connected to qdrant cloud")

COLLECTION_NAME = "knowledge_filter"
EMBEDDING_SIZE = 384

# delete the collection if already exists 
if client.collection_exists(COLLECTION_NAME):
    print(f"Deleting the existing collection : {COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)

# create collection 
client.create_collection(
    collection_name = COLLECTION_NAME,
    vectors_config = VectorParams(
        size = EMBEDDING_SIZE,
        distance = Distance.COSINE,
    ),
)

print(f"collection created : {COLLECTION_NAME}")
print(f"Vector size : {EMBEDDING_SIZE}")
print("Distance: COSINE")

# create payload index, this time on category only...
client.create_payload_index(
    collection_name = COLLECTION_NAME,
    field_name = "category",
    field_schema = PayloadSchemaType.KEYWORD,
)

## load our knowledge.json
with open("knowledge.json", "r", encoding="utf-8") as f:
    documents = json.load(f)


print("Loading embedding model")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("embedding model is ready")

texts = [document["text"] for document in documents]

embeddings = model.encode(texts)
print(f"generating {len(embeddings)} embeddings")
print(f"embedding size : {len(embeddings[0])}")


## here create qdrants points 
## Points are as same as rows in SQL db, we call it points in vectorDB, 
points = []

for i in range(len(documents)):
    point = PointStruct(
        id = i + 1,
        vector = embeddings[i].tolist(),
        payload = documents[i]
    )

    points.append(point)


## now upload to qdrant 
client.upsert(
    collection_name = COLLECTION_NAME,
    points = points 
)

print(f"uploaded {len(points)} document in qdrant")

## now at this step we are create our search function 
def search(query, top_k=3):
    # convert the question into an embeddings 
    query_vector = model.encode(query).tolist()

    # search qdrant for similar vectors 
    results = client.query_points(
        collection_name = COLLECTION_NAME,
        query = query_vector,
        limit = top_k,
        with_payload = True
    )

    return results.points

def search_with_filter(query, query_filter = None, top_k = 3):
    quert_vector = model.encode(query).tolist()

    results = client.query_points(
        collection_name = COLLECTION_NAME,
        query = quert_vector,
        limit = top_k,
        with_payload = True,
        query_filter = query_filter,
    )

    return results.points


# There are three field conditions in filter
# 1 - must : where we can add as many fields as we want, and all are searchable
# 2 - must_not: here we include only those categories which we don't want to search
# 3 - should: this is used when, we want either one or more than one fields is true
reimbursement_filter = Filter(
    must=[
        FieldCondition(
            key="category",
            match=MatchValue(value="reimbursement")
        )
    ]
)

## test search
query = "how many vacation do i get?"

results = search_with_filter(query, reimbursement_filter, top_k=3)

print("\nSearch resutls")

for result in results:
    print(f"print score: {result.score: .3f}")
    print(result.payload["text"])
    print()


# in this step just connect to groq 
groq_client = Groq(api_key=GROQ_API_KEY)
groq_model = "openai/gpt-oss-120b"

def ask_llm(question, context):
    prompt = f"""
    Answer the question using only the information provided below

    Context:
    {context}

    Question: {question}

    If the answer is not present in the context, Say:
    "I don't know based on the provided information"
"""
    messages = [
        {
            "role": "user",
            "context": prompt
        }
    ]

    response = groq_client.chat.completions.create(model = groq_model, messages=messages)

    return response.choices[0].message.content

# in this step our Rag pipeline is going to complete fully
question = "How many vacation days do i get?"
results = search(question, top_k=3)

# extract text from search results 
context = "\n".join(
    result.payload["text"]
    for result in results
)

answer = ask_llm(question, context)
print("\nFinal Answer")
print(answer)

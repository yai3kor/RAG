import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

#loading your knowledge base
print("Loading knowledge base...")
df = pd.read_json("data/train.jsonl", lines=True)
df['document_text'] = "Question: " + df['question'] + "\nAnswer: " + df['answer']
documents = df['document_text'].tolist()

#Loading Local Embedding Model
print("Loading local sentence-transformer model...")
# This model runs on your machine, no API key needed.
model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda')

#Generating Embeddings Locally
print("Generating embeddings for the knowledge base (this may take a while)...")
# The model.encode function handles batching automatically for efficiency.
embeddings = model.encode(documents, show_progress_bar=True)
embeddings_matrix = np.array(embeddings).astype("float32")
print(f"Generated {len(embeddings_matrix)} embeddings.")

#Build and Save FAISS Index
print("Building FAISS index...")
dimension = embeddings_matrix.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings_matrix)

faiss.write_index(index, "models/medqa_faiss.index")
df.to_csv("data/medqa_documents.csv", index=False)
print("FAISS index and documents saved.")







'''
import os
import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 1. Load your knowledge base (the training data)
df = pd.read_json("data/train.jsonl", lines=True)
# Combine Q&A to form a single document for retrieval
df['document_text'] = "Question: " + df['question'] + "\nAnswer: " + df['answer']

# 2. Get Embeddings from OpenAI
def get_embeddings(texts, model="text-embedding-ada-002"):
    response = client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in response.data]

print("Generating embeddings for the knowledge base...")
embeddings = get_embeddings(df['document_text'].tolist())
embeddings_matrix = np.array(embeddings).astype("float32")

# 3. Build and Save FAISS Index
dimension = embeddings_matrix.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings_matrix)

faiss.write_index(index, "models/medqa_faiss.index")
df.to_csv("data/medqa_documents.csv", index=False) # Save documents for lookup
print("FAISS index and documents saved.")

'''


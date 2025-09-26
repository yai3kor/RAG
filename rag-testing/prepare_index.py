# prepare_index.py
import torch
import numpy as np
import faiss
import nltk
from sentence_transformers import SentenceTransformer
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

nltk.data.path.append('./nltk_data')

def prepare_indexed_dataset(corpus_path: str = "my_corpus.txt", index_path: str = "sentence_index.faiss"):

    nltk.download('punkt', download_dir='./nltk_data')
    nltk.download('punkt_tab', download_dir='./nltk_data')
    print("Loading text corpus...")
    with open(corpus_path, 'r', encoding='utf-8') as f:
        text_corpus = f.read()

    print("Separating text into sentences")
    sentences = nltk.sent_tokenize(text_corpus)
    
    print(f"Original sentence count: {len(sentences)}")
    sentences = [s.strip() for s in sentences if 10 < len(s.split()) < 30]
    print(f"Filtered sentence count (10-30 words): {len(sentences)}")

    print("Loading sentence embedding model ('all-MiniLM-L6-v2')")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

    print("Embedding sentences to vectors")
    sentence_embeddings = embedding_model.encode(sentences, convert_to_tensor=True, show_progress_bar=True)
    
    sentence_embeddings_np = sentence_embeddings.cpu().numpy()
    faiss.normalize_L2(sentence_embeddings_np)
    
    embedding_dim = sentence_embeddings.shape[1]
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(sentence_embeddings_np)
    
    print(f"Saving FAISS index to {index_path}")
    faiss.write_index(index, index_path)
    
    with open("indexed_sentences.txt", "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")
            
    print("Index preparation complete.")

if __name__ == "__main__":
    prepare_indexed_dataset()
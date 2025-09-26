import torch
import faiss
import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
from datasets import load_dataset
from peft import PeftModel
from tqdm import tqdm

# --- Configuration ---
BASE_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH = "./squad-llama3-adapter" # <-- Path to your adapter
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
FAISS_INDEX_PATH = "squad_faiss.index"
DOCUMENTS_PATH = "squad_corpus.csv"
RESULTS_PATH = "results_rag_finetuned.jsonl"
BATCH_SIZE = 8

# --- 1. Load Models and Data ---
print("Loading models and data for RAG with FINE-TUNED LLM...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device='cuda')
index = faiss.read_index(FAISS_INDEX_PATH)
df_docs = pd.read_csv(DOCUMENTS_PATH)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, padding_side='left')
tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto"
)

# --- LOAD THE FINE-TUNED ADAPTER ---
llm_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
# ------------------------------------

llm_model.config.pad_token_id = tokenizer.eos_token_id
llm_model.eval()

test_dataset = load_dataset("squad", split="validation").select(range(100))

def process_squad_entry(entry):
    return {"question": entry['question'], "reference_answer": entry['answers']['text'][0]}
processed_test_set = test_dataset.map(process_squad_entry)
print("Models and data loaded successfully.")

# --- 2. Run RAG Inference ---
results = []
for i in tqdm(range(0, len(processed_test_set), BATCH_SIZE)):
    batch_entries = processed_test_set[i:i + BATCH_SIZE]
    batch_questions = batch_entries['question']
    batch_refs = batch_entries['reference_answer']

    query_embeddings = embedding_model.encode(batch_questions, convert_to_tensor=True)
    query_vectors = query_embeddings.cpu().detach().numpy().astype('float32')
    
    distances, indices = index.search(query_vectors, k=2)
    
    prompts = []
    for j, question in enumerate(batch_questions):
        retrieved_docs = [df_docs.iloc[idx]['answer'] for idx in indices[j]]
        context = "\n\n---\n\n".join(retrieved_docs)
        prompt = f"Based on the following context, answer the question.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
        prompts.append(prompt)
        
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
    
    with torch.no_grad():
        outputs = llm_model.generate(**inputs, max_new_tokens=15, eos_token_id=tokenizer.eos_token_id)
    
    generated_texts = tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    for j in range(len(batch_questions)):
        results.append({
            "question": batch_questions[j],
            "reference_answer": batch_refs[j],
            "generated_answer": generated_texts[j].strip()
        })

# --- 3. Save Results ---
pd.DataFrame(results).to_json(RESULTS_PATH, orient='records', lines=True)
print(f"\nInference complete! RAG (Fine-Tuned Model) results saved to {RESULTS_PATH}")
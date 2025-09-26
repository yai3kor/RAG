import torch
import faiss
import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
from datasets import load_dataset
from tqdm import tqdm

# --- Configuration ---
BASE_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
FAISS_INDEX_PATH = "models/medqa_faiss.index"
DOCUMENTS_PATH = "data/medqa_documents.csv"
TEST_DATA_PATH = "data/test.jsonl"
RESULTS_PATH = "data/results_rag_2.jsonl"
BATCH_SIZE = 1 # Adjust based on your GPU VRAM

# --- 1. Load All Necessary Models and Data ---
print("Loading models and data...")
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
llm_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto"
)
llm_model.config.pad_token_id = tokenizer.eos_token_id
llm_model.eval()

test_dataset = load_dataset("json", data_files=TEST_DATA_PATH, split="train")
print("Models and data loaded successfully.")

# --- 2. Run RAG Inference on the Entire Test Set ---
results = []
for i in tqdm(range(0, len(test_dataset), BATCH_SIZE)):
    batch_entries = test_dataset[i:i + BATCH_SIZE]
    batch_questions = batch_entries['question']
    batch_refs = batch_entries['answer']
    
    # Step 1: Embed all questions in the batch
    query_embeddings = embedding_model.encode(batch_questions, convert_to_tensor=True)
    query_vectors = query_embeddings.cpu().detach().numpy().astype('float32')
    
    # Step 2: Retrieve documents for all questions in the batch
    distances, indices = index.search(query_vectors, k=2) # Retrieve top-3 docs per question
    
    prompts = []
    for j, question in enumerate(batch_questions):
        # Create context for each question
        retrieved_docs = [df_docs.iloc[idx]['document_text'] for idx in indices[j]]
        context = "\n\n---\n\n".join(retrieved_docs)
        
        # Step 3: Construct a restrictive prompt
        prompt = f"""
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a medical expert. Your task is to answer the following multiple-choice question based only on the provided context.

Instructions:
1. Read the context and the question carefully.
2. Identify the correct option (A, B, C, or D).
3. Respond with the full text of the correct option, and nothing else.

For example, if the correct option is "A: a fruit", your answer should be exactly "a fruit".<|eot_id|><|start_header_id|>user<|end_header_id|>

**Context:**
{context}

**Question:**
{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
        prompts.append(prompt)
        
    # Step 4: Generate answers for the entire batch
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to("cuda")
    
    with torch.no_grad():
        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=20, # Limit output to be concise
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated_texts = tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    # Store results
    for j in range(len(batch_questions)):
        results.append({
            "question": batch_questions[j],
            "reference_answer": batch_refs[j],
            "generated_answer": generated_texts[j].strip()
        })

# --- 3. Save Results ---
results_df = pd.DataFrame(results)
results_df.to_json(RESULTS_PATH, orient='records', lines=True)

print(f"\nInference complete! RAG results saved to {RESULTS_PATH}")
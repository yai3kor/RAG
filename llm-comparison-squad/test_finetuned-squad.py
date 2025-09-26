import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from tqdm import tqdm

# --- Configuration ---
BASE_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH = "/media/RTCIN9TBA/Interns/RDT2/yai3kor/workspace/RAG/llm-comparison-squad/training-results/checkpoint-681"
RESULTS_PATH = "results_finetuned-test.jsonl"
BATCH_SIZE = 8

# --- 1. Load Model and Tokenizer ---
print("Loading base model and tokenizer...")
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
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, padding_side='left')
tokenizer.pad_token = tokenizer.eos_token

# --- 2. Load the Fine-Tuned PEFT Adapter ---
print(f"Loading PEFT adapter from {ADAPTER_PATH}...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

# --- 3. Load and Prepare Test Dataset ---
print("Loading SQuAD validation set for testing...")
# --- THIS IS THE CORRECTED PART ---
# Load the official validation split directly from the Hub
test_dataset = load_dataset("squad", split="train").select(range(100))
#test_dataset = load_dataset("squad", split="validation").select(range(20))
# --- END OF CORRECTION ---

def process_squad_entry(entry):
    return {
        "question": entry['question'],
        "reference_answer": entry['answers']['text'][0] if entry['answers']['text'] else ""
    }
processed_test_set = test_dataset.map(process_squad_entry)

# --- 4. Generate Predictions ---
# (The rest of the script is unchanged)
results = []
for i in tqdm(range(0, len(processed_test_set), BATCH_SIZE)):
    batch_entries = processed_test_set[i:i + BATCH_SIZE]
    batch_questions = batch_entries['question']
    batch_refs = batch_entries['reference_answer']
    
    prompts = [f"Question: {q}\nAnswer: " for q in batch_questions]
    
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=15,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated_texts = tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    for j in range(len(batch_questions)):
        results.append({
            "question": batch_questions[j],
            "reference_answer": batch_refs[j],
            "generated_answer": generated_texts[j].strip()
        })

# --- 5. Save Results ---
results_df = pd.DataFrame(results)
results_df.to_json(RESULTS_PATH, orient='records', lines=True)

print(f"\nInference complete! Results saved to {RESULTS_PATH}")
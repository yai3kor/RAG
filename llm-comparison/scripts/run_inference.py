import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from tqdm import tqdm

#Configuration
BASE_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH = "./models/llama3-8b-medqa-adapter"
TEST_DATA_PATH = "data/test.jsonl"
RESULTS_PATH = "data/results_finetuned_clean_prompt.json"
BATCH_SIZE = 8 

#Quantization Config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

#loading Model and Tokenizer
print("Loading base model and tokenizer")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_NAME,
    padding_side='left' # setting padding as left
)
tokenizer.pad_token = tokenizer.eos_token

#loading adapter and finalize Model
print(f"Loading PEFT adapter from {ADAPTER_PATH}...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.config.pad_token_id = tokenizer.eos_token_id
model.eval()

#loading test dataset
print(f"Loading test data from {TEST_DATA_PATH}...")
test_dataset = load_dataset("json", data_files=TEST_DATA_PATH, split="train")

'''
#generating predictions in batches
results = []
for i in tqdm(range(0, len(test_dataset), BATCH_SIZE)):
    batch_entries = test_dataset[i:i + BATCH_SIZE]
    batch_questions = batch_entries['question']
    batch_refs = batch_entries['answer']
    
    prompts = [f"Question: {q}\nAnswer: " for q in batch_questions]
    
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=100, 
            eos_token_id=tokenizer.eos_token_id
        )
'''
results = []
for i in tqdm(range(0, len(test_dataset), BATCH_SIZE)):
    batch_entries = test_dataset[i:i + BATCH_SIZE]
    batch_questions = batch_entries['question']
    batch_refs = batch_entries['answer']
    
    # --- PROMPT CORRECTION ---
    # Instruct the model to be concise
    prompts = [f"Question: {q}\n\nProvide only the name of the diagnosis.\nAnswer: " for q in batch_questions]
    
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=20,  #TOKEN LIMIT CORRECTION
            eos_token_id=tokenizer.eos_token_id
        )


    
    generated_texts = tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    #storing results
    for j in range(len(batch_questions)):
        results.append({
            "question": batch_questions[j],
            "reference_answer": batch_refs[j],
            "generated_answer": generated_texts[j].strip()
        })


#saveing results
results_df = pd.DataFrame(results)
results_df.to_json(RESULTS_PATH, orient='records', lines=True)

print(f"\nInference complete! Results saved to {RESULTS_PATH}")
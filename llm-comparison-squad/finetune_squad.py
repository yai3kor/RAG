import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer

# --- 0. Data Loading and Preparation ---
print("Loading SQuAD dataset...")
full_dataset = load_dataset("squad", split="train")

def process_squad_entry(entry):
    return {
        "question": entry['question'],
        "answer": entry['answers']['text'][0] if entry['answers']['text'] else ""
    }

print("Processing and cleaning the dataset...")
processed_dataset = full_dataset.map(process_squad_entry)
processed_dataset = processed_dataset.filter(lambda x: len(x['answer']) > 0)

train_set = processed_dataset.train_test_split(test_size=500, seed=42)['train']
print(f"Using a training set of size: {len(train_set)}")


# --- 1. Model and Tokenizer Setup ---
BASE_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH = "./squad-llama3-adapter"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME, quantization_config=bnb_config, device_map="auto"
)
base_model.config.pad_token_id = tokenizer.eos_token_id

# --- 2. PEFT and LoRA Configuration ---
base_model.gradient_checkpointing_enable()
model_to_train = prepare_model_for_kbit_training(base_model)

lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    bias="none", task_type="CAUSAL_LM"
)
model_to_train = get_peft_model(model_to_train, lora_config)
model_to_train.print_trainable_parameters()

# --- 3. Pre-format the Dataset for the Trainer ---
def format_prompt(example):
    return f"Question: {example['question']}\nAnswer: {example['answer']}"

# Create a new 'text' column with the formatted prompts
formatted_train_set = train_set.map(lambda x: {'text': format_prompt(x)})


# --- 4. Training ---
training_args = TrainingArguments(
    output_dir="./training-results",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=16,
    learning_rate=2e-4,
    #max_steps=100,
    num_train_epochs=1, 
    logging_steps=10,
    fp16=True,
)

trainer = SFTTrainer(
    model=model_to_train,
    train_dataset=formatted_train_set, # <-- Use the new formatted dataset
    dataset_text_field="text",         # <-- Tell the trainer to use the 'text' column
    peft_config=lora_config,
    max_seq_length=512,
    tokenizer=tokenizer,
    args=training_args
)

print("Starting fine-tuning...")
trainer.train()
trainer.save_model(ADAPTER_PATH)
print(f"Fine-tuned adapter saved to {ADAPTER_PATH}")
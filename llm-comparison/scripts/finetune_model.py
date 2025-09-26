import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
# Add necessary PEFT imports
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer

# 1. Model and Tokenizer Setup
model_name = "meta-llama/Llama-3.1-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# 2. QLoRA Configuration
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# 3. LoRA Configuration
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

# 4. Load Base Model
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)
base_model.config.pad_token_id = tokenizer.pad_token_id

# 5. Prepare Model for k-bit Training and Apply PEFT  
print("Preparing model for k-bit training")
#base_model.gradient_checkpointing_enable() # Optional: reduces memory usage further
model = prepare_model_for_kbit_training(base_model)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters() # Prints a summary of trainable vs. non-trainable params

# 6. Load and Format Dataset
def format_prompt(example):
    return f"Question: {example['question']}\nAnswer: {example['answer']}"

dataset = load_dataset("json", data_files="data/train.jsonl", split="train")
formatted_dataset = dataset.map(lambda x: {"text": format_prompt(x)})

# 7. Initialize Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=formatted_dataset,
    peft_config=lora_config,
    dataset_text_field="text",  # <-- ADD THIS BACK
    max_seq_length=1024,      # <-- MOVE THIS BACK
    tokenizer=tokenizer,
    args=TrainingArguments(
        output_dir="./results/llama3.1-8b-medqa-finetuned",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=2e-4,
        max_steps=500,
        logging_steps=25,
        save_steps=100,
        fp16=True,
    ),
)

# 8. Start Fine-tuning
print("Starting fine-tuning with Llama-3-8B-Instruct")
trainer.train()

# 9. Save the trained adapter
trainer.save_model("./models/llama3-8b-medqa-adapter")
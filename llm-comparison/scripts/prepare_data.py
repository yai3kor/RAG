import os
import json
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import pandas as pd

def create_output_directory(path):
    """Creates the output directory if it doesn't exist."""
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"Created directory: {path}")

def format_question(example):
    """
    Formats a raw MedQA example into a clean question and extracts the correct answer.
    
    Args:
        example (dict): A dictionary representing a single data point from MedQA.
        
    Returns:
        dict: A dictionary with 'question' and 'answer' keys, or None if formatting fails.
    """
    try:
        # The main question or statement
        question_stem = example['question']
        
        # The list of options, typically stored in a dictionary
        options = example['options']
        
        # The index of the correct answer (e.g., 'A', 'B', 'C')
        answer_key = example['answer_idx']
        
        # The text of the correct answer
        correct_answer = options[answer_key]
        
        # Format the full question including the options for context
        # This helps the model understand it's a multiple-choice context.
        formatted_options = "\n".join([f"{key}: {value}" for key, value in options.items()])
        full_question = f"{question_stem}\n\nOptions:\n{formatted_options}"
        
        return {
            "question": full_question,
            "answer": correct_answer
        }
    except (KeyError, TypeError) as e:
        # Skip entries that don't have the expected format
        print(f"Skipping malformed entry: {example}. Error: {e}")
        return None

def main():
    """
    Main function to load, process, split, and save the MedQA dataset.
    """
    # --- Configuration ---
    # NOTE: You may need to download the MedQA data from Hugging Face or another source first.
    # We use the 'GBaker/MedQA-USMLE-4-options' configuration as an example.
    dataset_name = "GBaker/MedQA-USMLE-4-options"
    output_dir = "data"
    train_filename = os.path.join(output_dir, "train.jsonl")
    test_filename = os.path.join(output_dir, "test.jsonl")
    test_size = 0.1 # 10% of the data will be used for testing
    random_state = 42 # Ensures the split is the same every time

    # --- 1. Create Output Directory ---
    create_output_directory(output_dir)

    # --- 2. Load Raw Dataset ---
    print(f"Loading raw dataset '{dataset_name}' from Hugging Face Hub...")
    # We load all available splits and combine them
    dataset = load_dataset(dataset_name, split='train') # Adjust split if necessary
    print("Dataset loaded successfully.")

    # --- 3. Process and Format Data ---
    print("Processing and formatting data...")
    processed_data = [format_question(ex) for ex in dataset]
    # Filter out any entries that failed to process
    processed_data = [item for item in processed_data if item is not None]
    
    if not processed_data:
        print("No data was processed. Please check the dataset format and keys.")
        return

    print(f"Successfully processed {len(processed_data)} entries.")

    # --- 4. Split Data ---
    print(f"Splitting data into training and testing sets (Test size: {test_size})...")
    train_data, test_data = train_test_split(
        processed_data, 
        test_size=test_size, 
        random_state=random_state
    )
    print(f"Training set size: {len(train_data)}")
    print(f"Test set size: {len(test_data)}")

    # --- 5. Save Processed Files ---
    # Save as JSON Lines format (.jsonl or .json), where each line is a JSON object.
    # This is efficient for streaming and is used by many NLP libraries.
    print(f"Saving training data to {train_filename}...")
    with open(train_filename, 'w', encoding='utf-8') as f:
        for entry in train_data:
            json.dump(entry, f)
            f.write('\n')
            
    print(f"Saving test data to {test_filename}...")
    with open(test_filename, 'w', encoding='utf-8') as f:
        for entry in test_data:
            json.dump(entry, f)
            f.write('\n')

    print("\nData preparation complete!")
    print(f"Files are saved in the '{output_dir}' directory.")

if __name__ == "__main__":
    main()
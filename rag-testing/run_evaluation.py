# run_evaluation.py
import json
import numpy as np
import torch
import nltk
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from evaluate import load
from rag_system import RAG_System
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

def calculate_custom_cosine_similarity(predictions, references, model):
    nltk.download('punkt', quiet=True)
    scores = []
    for pred, ref in zip(predictions, references):
        pred_sentences = nltk.sent_tokenize(pred)
        ref_sentences = nltk.sent_tokenize(ref)

        if not pred_sentences or not ref_sentences:
            scores.append(0)
            continue

        pred_embeddings = model.encode(pred_sentences, convert_to_tensor=True)
        ref_embeddings = model.encode(ref_sentences, convert_to_tensor=True)

        cosine_matrix = util.cos_sim(pred_embeddings, ref_embeddings)
        
        # For each generated sentence, find the max similarity with any reference sentence
        max_sim_scores, _ = torch.max(cosine_matrix, dim=1)
        
        # Average these max scores
        avg_max_sim = torch.mean(max_sim_scores).item()
        scores.append(avg_max_sim)
        
    return {"custom_cosine_similarity": np.mean(scores)}

def main():
    print("Starting evaluation process...")
    
    # 1. Load test dataset
    with open('test_dataset.json', 'r') as f:
        test_data = json.load(f)
    
    questions = [item['question'] for item in test_data]
    reference_answers = [item['reference_answer'] for item in test_data]

    # 2. Initialize RAG System
    rag = RAG_System()
    
    # 3. Generate answers for all test questions
    print(f"\nGenerating answers for {len(questions)} test questions...")
    generated_answers = []
    for question in tqdm(questions):
        answer = rag.answer_question(question)
        generated_answers.append(answer)

    # --- Start of New Code ---
    # 4. Save results to JSON
    print("\nSaving generated answers to evaluation_results.json...")
    results_data = []
    for i in range(len(questions)):
        results_data.append({
            "question": questions[i],
            "reference_answer": reference_answers[i],
            "generated_answer": generated_answers[i]
        })
    
    with open("evaluation_results.json", "w") as f:
        json.dump(results_data, f, indent=4)
    # --- End of New Code ---

    # 5. Load standard metrics from Hugging Face Evaluate
    print("\nCalculating metrics...")
    rouge = load('rouge')
    bleu = load('sacrebleu')
    meteor = load('meteor')

    # 6. Calculate scores
    rouge_score = rouge.compute(predictions=generated_answers, references=reference_answers)
    bleu_score = bleu.compute(predictions=generated_answers, references=[[r] for r in reference_answers])
    meteor_score = meteor.compute(predictions=generated_answers, references=reference_answers)
    
    # Calculate the custom cosine similarity from the paper
    cs_score = calculate_custom_cosine_similarity(generated_answers, reference_answers, rag.embedding_model)

    print("\n--- Evaluation Results ---")
    print(f"ROUGE: {rouge_score}")
    print(f"BLEU: {bleu_score}")
    print(f"METEOR: {meteor_score}")
    print(f"Custom Cosine Similarity: {cs_score}")
    print("------------------------\n")

if __name__ == "__main__":
    main()
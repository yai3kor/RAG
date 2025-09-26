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

# Add this line to tell NLTK where to find your downloaded data
nltk.data.path.append('./nltk_data')

def calculate_custom_cosine_similarity(predictions, references, model):
    """
    Calculates the custom cosine similarity score as described in the paper [cite: 87, 101-106].
    """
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
        
        max_sim_scores, _ = torch.max(cosine_matrix, dim=1)
        avg_max_sim = torch.mean(max_sim_scores).item()
        scores.append(avg_max_sim)
        
    return {"custom_cosine_similarity": np.mean(scores)}

def main():
    print("Starting evaluation process...")
    
    # Load the new medical test dataset
    with open('medical_test_dataset.json', 'r') as f:
        test_data = json.load(f)
    
    questions = [item['question'] for item in test_data]
    reference_answers = [item['reference_answer'] for item in test_data]

    # Initialize RAG System
    rag = RAG_System()
    
    # Generate answers for all test questions
    print(f"\nGenerating answers for {len(questions)} test questions...")
    generated_answers = []
    for question in tqdm(questions):
        answer = rag.answer_question(question)
        generated_answers.append(answer)

    # Save results to JSON
    print("\nSaving generated answers to medical_evaluation_results.json...")
    results_data = []
    for i in range(len(questions)):
        results_data.append({
            "question": questions[i],
            "reference_answer": reference_answers[i],
            "generated_answer": generated_answers[i]
        })
    
    with open("medical_evaluation_results.json", "w") as f:
        json.dump(results_data, f, indent=4)

    # Load and calculate metrics
    print("\nCalculating metrics...")
    rouge = load('rouge')
    bleu = load('sacrebleu')
    meteor = load('meteor')

    rouge_score = rouge.compute(predictions=generated_answers, references=reference_answers)
    bleu_score = bleu.compute(predictions=generated_answers, references=[[r] for r in reference_answers])
    meteor_score = meteor.compute(predictions=generated_answers, references=reference_answers)
    cs_score = calculate_custom_cosine_similarity(generated_answers, reference_answers, rag.embedding_model)

    print("\n--- Evaluation Results ---")
    print(f"ROUGE: {rouge_score}")
    print(f"BLEU: {bleu_score}")
    print(f"METEOR: {meteor_score}")
    print(f"Custom Cosine Similarity: {cs_score}")
    print("------------------------\n")

if __name__ == "__main__":
    main()
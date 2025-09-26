import pandas as pd
from rouge_score import rouge_scorer
from nltk.translate.meteor_score import meteor_score
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# --- Configuration ---
RESULTS_PATH = "data/results_rag_2.jsonl"

# --- 1. Load Data ---
print(f"Loading results from {RESULTS_PATH}...")
df = pd.read_json(RESULTS_PATH, lines=True)
predictions = df['generated_answer'].tolist()
references = df['reference_answer'].tolist()

# --- 2. Initialize Scorers ---
print("Initializing metric scorers...")
rouge_calculator = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2') # For cosine similarity

# --- 3. Calculate ROUGE ---
def calculate_rouge(preds, refs):
    scores = [rouge_calculator.score(ref, pred) for ref, pred in zip(refs, preds)]
    r1 = sum([s['rouge1'].fmeasure for s in scores]) / len(scores)
    r2 = sum([s['rouge2'].fmeasure for s in scores]) / len(scores)
    rL = sum([s['rougeL'].fmeasure for s in scores]) / len(scores)
    return {"ROUGE-1": r1, "ROUGE-2": r2, "ROUGE-L": rL}

print("\nCalculating ROUGE scores...")
rouge_scores = calculate_rouge(predictions, references)
for key, value in rouge_scores.items():
    print(f"{key}: {value:.4f}")

# --- 4. Calculate METEOR ---
def calculate_meteor(preds, refs):
    tokenized_refs = [[ref.split()] for ref in refs]
    tokenized_preds = [pred.split() for pred in preds]
    scores = [meteor_score(ref, pred) for ref, pred in zip(tokenized_refs, tokenized_preds)]
    return {"METEOR": sum(scores) / len(scores)}

print("\nCalculating METEOR scores...")
meteor_scores = calculate_meteor(predictions, references)
print(f"METEOR: {meteor_scores['METEOR']:.4f}")

# --- 5. Calculate Cosine Similarity ---
def calculate_cosine_similarity(preds, refs):
    pred_embeddings = embedding_model.encode(preds)
    ref_embeddings = embedding_model.encode(refs)
    similarities = cosine_similarity(pred_embeddings, ref_embeddings)
    # Get the diagonal of the similarity matrix
    avg_similarity = similarities.diagonal().mean()
    return {"Cosine Similarity": avg_similarity}

print("\nCalculating Cosine Similarity...")
cosine_scores = calculate_cosine_similarity(predictions, references)
print(f"Cosine Similarity: {cosine_scores['Cosine Similarity']:.4f}")
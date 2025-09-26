# prepare_medical_corpus.py
from datasets import load_dataset
from tqdm import tqdm
import os

def create_medical_corpus(output_file: str = "medical_corpus.txt", num_articles: int = 1000):
    """
    Downloads the PubMed summarization dataset and creates a text corpus from article texts.
    """
    print("Loading PubMed dataset from Hugging Face...")
    
    # This dataset is well-formatted and easy to load
    dataset = load_dataset("ccdv/pubmed-summarization", split='train', streaming=True)
    
    print(f"Processing a sample of {num_articles} articles to create the corpus...")
    
    articles_processed = 0
    with open(output_file, "w", encoding="utf-8") as f:
        for entry in tqdm(dataset, total=num_articles):
            if articles_processed >= num_articles:
                break
            
            # Use the main 'article' text as our knowledge source
            article_text = entry.get('article', '')
            
            if article_text and isinstance(article_text, str) and article_text.strip():
                f.write(article_text.strip() + "\n\n")
                articles_processed += 1
                    
    if articles_processed > 0:
        print(f"Successfully created corpus at '{output_file}' with {articles_processed} articles.")
    else:
        print("Could not find any articles in the sample to create the corpus.")


if __name__ == "__main__":
    create_medical_corpus()
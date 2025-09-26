# rag_system.py
import torch
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

class RAG_System:
    def __init__(self, index_path="sentence_index.faiss", sentences_path="indexed_sentences.txt"):
        print("Initializing RAG System...")
        #self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device="cpu"
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
        
        print("Loading FAISS index and sentences...")
        self.index = faiss.read_index(index_path)
        with open(sentences_path, 'r', encoding='utf-8') as f:
            self.sentences = [line.strip() for line in f.readlines()]
            
        print("Loading Generative Language Model (LlaMA-2-7B)...")
        model_id = "meta-llama/Llama-2-7b-chat-hf" 
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, device_map='auto'
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def answer_question(self, question: str, similarity_threshold: float = 0.5):
        question_embedding = self.embedding_model.encode(question, convert_to_tensor=True)
        question_embedding_np = question_embedding.cpu().numpy().reshape(1, -1)
        faiss.normalize_L2(question_embedding_np)

        distances, indices = self.index.search(question_embedding_np, k=len(self.sentences))
        
        context_sentences = []
        for i, score in enumerate(distances[0]):
            if score >= similarity_threshold:
                context_sentences.append(self.sentences[indices[0][i]])
        
        if not context_sentences:
            return "Could not find relevant information."

        context = " ".join(context_sentences)
        
        prompt = f"""
        [INST] <<SYS>>
        You are a helpful assistant. Answer the question based only on the context provided below.
        <</SYS>>

        Context: {context}

        Question: {question} [/INST]
        """
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        outputs = self.model.generate(
            **inputs, max_new_tokens=256, temperature=0.7, do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = response.split("[/INST]")[-1].strip()
        
        return answer
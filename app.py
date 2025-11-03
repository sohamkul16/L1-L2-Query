# # app.py
# import os
# import pickle
# import json
# from flask import Flask, render_template, request, jsonify
# from sentence_transformers import SentenceTransformer, util
# import numpy as np
# import requests
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# import torch

# from dotenv import load_dotenv
# load_dotenv()

# # ---- Config ----
# GEMINI_API_KEY = os.getenv("AIzaSyB-Knibwdv7TgoQRu5jPEJzrj7GzhEhfrI")  # set in .env if available
# GEMINI_API_URL = os.getenv("GEMINI_API_URL", "https://api.example.com/generate")  # placeholder

# # ---- Load local models / data ----
# print("Loading classifier and vectorizer...")
# with open("models/vectorizer.pkl", "rb") as f:
#     vectorizer = pickle.load(f)
# with open("models/clf_model.pkl", "rb") as f:
#     clf = pickle.load(f)

# print("Loading FAQ data...")
# with open("models/faq_data.pkl", "rb") as f:
#     faq_df, faq_embeddings = pickle.load(f)

# # Convert embeddings to numpy array
# faq_embeddings = np.array(faq_embeddings)

# print("Loading embedding model...")
# embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# # Load small generator (flan-t5-small) — CPU
# print("Loading local generator (flan-t5-small)... this may take a while on first run.")
# tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
# gen_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
# device = torch.device("cpu")
# gen_model.to(device)

# # Flask app
# app = Flask(__name__)

# # -------------------------------------------
# # Utilities
# # -------------------------------------------
# def classify_query(query):
#     X = vectorizer.transform([query])
#     prob = clf.predict_proba(X)[0] if hasattr(clf, "predict_proba") else None
#     pred = clf.predict(X)[0]
#     confidence = max(prob) if prob is not None else None
#     return pred, float(confidence) if confidence is not None else None

# def faq_retrieve(query, top_k=1, threshold=0.6):
#     q_emb = embed_model.encode([query], convert_to_tensor=False)
#     # cosine similarity
#     sims = util.cos_sim(q_emb, faq_embeddings)[0].cpu().numpy() if hasattr(util.cos_sim(q_emb, faq_embeddings)[0], 'cpu') else util.cos_sim(q_emb, faq_embeddings)[0].numpy()
#     # fallback: make sure sims is numpy array
#     sims = np.array(sims).reshape(-1)
#     idxs = sims.argsort()[::-1][:top_k]
#     best_score = sims[idxs[0]]
#     best_answer = faq_df.iloc[idxs[0]]['answer']
#     return best_answer, float(best_score), idxs.tolist()

# def retrieve_rag_context(query, docs_path="sample_data/rag_docs.txt", top_k=2):
#     # inline small retrieval: load docs, embed them, compute similarity
#     with open(docs_path, "r", encoding="utf-8") as f:
#         docs = [line.strip() for line in f.readlines() if line.strip()]
#     doc_embs = embed_model.encode(docs, convert_to_tensor=False)
#     q_emb = embed_model.encode([query], convert_to_tensor=False)
#     sims = util.cos_sim(q_emb, doc_embs)[0].cpu().numpy() if hasattr(util.cos_sim(q_emb, doc_embs)[0], 'cpu') else util.cos_sim(q_emb, doc_embs)[0].numpy()
#     sims = np.array(sims).reshape(-1)
#     idxs = sims.argsort()[::-1][:top_k]
#     selected = [docs[i] for i in idxs]
#     return selected, [float(sims[i]) for i in idxs]

# def generate_with_local_model(context, query, max_length=200):
#     prompt = (
#         "You are a helpful technical support assistant. "
#         "Use the context below to answer the user's question in a short, clear, step-by-step manner.\n\n"
#         f"Context: {context}\n\nQuestion: {query}\nAnswer:"
#     )
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding=True).to(device)
#     outputs = gen_model.generate(
#         **inputs,
#         max_length=max_length,
#         do_sample=True,
#         top_p=0.9,
#         temperature=0.7,
#         no_repeat_ngram_size=2,
#         eos_token_id=tokenizer.eos_token_id
#     )
#     answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
#     # remove everything before 'Answer:' if present
#     if "Answer:" in answer:
#         answer = answer.split("Answer:")[-1].strip()
#     return answer

# def call_gemini_api(query, context=None):
#     """
#     Placeholder for Gemini API call. You must replace with real Gemini endpoint and auth.
#     The function returns text. If no API_KEY provided, return None.
#     """
#     api_key = GEMINI_API_KEY
#     if not api_key:
#         return None, "no_api_key"
#     # Example payload - adapt to actual Gemini API
#     payload = {
#         "prompt": f"Context: {context}\nQuestion: {query}\nAnswer:",
#         "max_tokens": 300
#     }
#     headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
#     try:
#         resp = requests.post(GEMINI_API_URL, headers=headers, json=payload, timeout=20)
#         if resp.status_code == 200:
#             data = resp.json()
#             # Adapt extraction depending on actual API response shape
#             return data.get("text") or data.get("response") or json.dumps(data), "ok"
#         else:
#             return None, f"status_{resp.status_code}"
#     except Exception as e:
#         return None, str(e)

# # -------------------------------------------
# # API endpoint for chat
# # -------------------------------------------
# @app.route("/")
# def index():
#     return render_template("index.html")

# @app.route("/ask", methods=["POST"])
# def ask():
#     body = request.get_json()
#     query = body.get("query", "").strip()
#     if not query:
#         return jsonify({"error": "empty query"}), 400

#     # 1) Classify
#     level_pred, conf = classify_query(query)

#     # 2) If L1 -> try FAQ retrieve
#     if level_pred == "L1":
#         answer, score, idxs = faq_retrieve(query, top_k=1)
#         # if low similarity, fallback to L2
#         if score < 0.55:
#             level_pred = "L2"
#         else:
#             return jsonify({"level": "L1", "answer": answer, "source": "FAQ", "score": score})

#     # 3) L2: RAG
#     if level_pred == "L2":
#         contexts, ctx_scores = retrieve_rag_context(query, top_k=2)
#         context_combined = "\n\n".join(contexts)
#         local_answer = generate_with_local_model(context_combined, query)
#         # simple heuristic: if local_answer is short / unhelpful, escalate
#         if local_answer is None or len(local_answer.strip()) < 8:
#             # escalate to L3
#             level_pred = "L3"
#         else:
#             return jsonify({"level": "L2", "answer": local_answer, "source": "RAG+LocalModel", "context": contexts, "ctx_scores": ctx_scores})

#     # 4) L3: External API (Gemini)
#     if level_pred == "L3":
#         # build context from top FAQ + rag docs
#         faq_ans, faq_score, _ = faq_retrieve(query, top_k=1)
#         contexts, ctx_scores = retrieve_rag_context(query, top_k=3)
#         context_combined = faq_ans + "\n\n" + "\n\n".join(contexts)
#         gemini_res, status = call_gemini_api(query, context_combined)
#         if gemini_res:
#             return jsonify({"level": "L3", "answer": gemini_res, "source": "GeminiAPI"})
#         else:
#             # fallback: return local L2 answer if exists, else an apology
#             fallback = local_answer if 'local_answer' in locals() and local_answer else "Sorry, we couldn't fetch a complete answer. Please contact support."
#             return jsonify({"level": "L3", "answer": fallback, "source": "fallback", "error": status})

#     # final fallback
#     return jsonify({"level": level_pred, "answer": "Sorry, I couldn't generate an answer.", "source": "none"})

# # -------------------------------------------
# if __name__ == "__main__":
#     app.run(debug=True, port=5000)


# from flask import Flask, render_template, request, jsonify
# import pickle
# import numpy as np
# import faiss
# import google.generativeai as genai
# from sklearn.feature_extraction.text import TfidfVectorizer

# # Initialize Flask app
# app = Flask(__name__)

# # Load FAQ data
# faq_data = pickle.load(open("faq_data.pkl", "rb"))

# # Load vector database for RAG
# rag_embeddings = pickle.load(open("vector_store.pkl", "rb"))
# rag_texts = pickle.load(open("rag_texts.pkl", "rb"))
# def handle_rag_or_gemini(query):
#     # Try RAG
#     rag_response, rag_conf = get_rag_answer(query)
#     if rag_conf > 0.5:
#         return rag_response, "L2 (RAG)"
#     else:
#         gemini_response = get_gemini_answer(query)
#         return gemini_response, "L3 (Gemini)"
# # Initialize TF-IDF vectorizer
# vector = vectorizer.transform([query])
# cosine_similarities = cosine_similarity(vector, faq_vectors).flatten()
# best_match = cosine_similarities.argmax()
# best_score = cosine_similarities[best_match]

# # Confidence threshold (tune as needed)
# THRESHOLD = 0.6  

# if best_score >= THRESHOLD:
#     response = faq_data[best_match]["answer"]
#     level = "L1 (FAQ)"
# else:
#     # Not confident enough → move to RAG
#     response, level = handle_rag_or_gemini(query)

# # Gemini API setup
# genai.configure(api_key="AIzaSyB-Knibwdv7TgoQRu5jPEJzrj7GzhEhfrI")
# model = genai.GenerativeModel("gemini-pro")

# def get_faq_answer(query):
#     query_vec = vectorizer.transform([query])
#     sim = np.dot(query_vec, X.T).toarray()
#     idx = np.argmax(sim)
#     if sim[0, idx] > 0.2:
#         return faq_answers[idx]
#     return None

# def get_rag_answer(query):
#     # Generate embedding using same model used in build_rag.py
#     from sentence_transformers import SentenceTransformer
#     embedder = SentenceTransformer('all-MiniLM-L6-v2')
#     query_emb = embedder.encode([query])
    
#     # Use FAISS to find nearest neighbor
#     index = faiss.IndexFlatL2(rag_embeddings.shape[1])
#     index.add(rag_embeddings)
#     D, I = index.search(query_emb, 1)
    
#     if D[0][0] < 0.8:
#         return rag_texts[I[0][0]]
#     return None

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/ask', methods=['POST'])
# def ask():
#     query = request.form['query']
#     response_type = "L1"

#     # Step 1: Check FAQ (L1)
#     faq_answer = get_faq_answer(query)
#     if faq_answer:
#         return jsonify({"level": "L1", "answer": faq_answer, "source": "FAQ"})

#     # Step 2: Try RAG (L2)
#     rag_answer = get_rag_answer(query)
#     if rag_answer:
#         return jsonify({"level": "L2", "answer": rag_answer, "source": "RAG+LocalModel"})

#     # Step 3: Fallback to Gemini (L3)
#     response = model.generate_content(query)
#     return jsonify({"level": "L3", "answer": response.text, "source": "Gemini API"})

# if __name__ == '__main__':
#     app.run(debug=True)




# from flask import Flask, render_template, request, jsonify
# import pickle
# import google.generativeai as genai
# from sklearn.metrics.pairwise import cosine_similarity
# import numpy as np
# import faiss
# import json
# from sentence_transformers import SentenceTransformer
# import torch

# # ------------------------------
# # Load stored FAQ data and vectorizer
# # ------------------------------
# with open("faq_data.pkl", "rb") as f:
#     faq_data = pickle.load(f)
# if isinstance(faq_data, dict):
#     faq_df = faq_data["faq_df"]
#     vectorizer = faq_data["vectorizer"]
#     faq_vectors = faq_data["faq_vectors"]
# else:
#     faq_df, vectorizer, faq_vectors = faq_data

# # ------------------------------
# # Load RAG data and FAISS index
# # ------------------------------
# with open("rag_data.pkl", "rb") as f:
#     rag_data = pickle.load(f)
# rag_texts = rag_data["texts"]
# rag_embeddings = rag_data["embeddings"]

# index = faiss.IndexFlatL2(rag_embeddings.shape[1])
# index.add(rag_embeddings.astype(np.float32))
# # ------------------------------
# # Configure Gemini API
# # ------------------------------
# genai.configure(api_key="AIzaSyBip8596Lx9lsg_skZBtoCMbvjCiIwGe9U")

# app = Flask(__name__)

# # ------------------------------
# # Helper: FAQ (L1)
# # ------------------------------
# def get_faq_answer(query):
#     query_vec = vectorizer.transform([query])
#     similarities = cosine_similarity(query_vec, faq_vectors).flatten()
#     best_idx = np.argmax(similarities)
#     best_score = similarities[best_idx]

#     print(f"[DEBUG] FAQ match score: {best_score:.2f}")

#     THRESHOLD = 0.65  # adjust 0.6–0.75 as needed
#     if best_score >= THRESHOLD:
#         return faq_df.iloc[best_idx]["answer"], "L1"
#     else:
#         return None, None

# # ------------------------------
# # Helper: RAG (L2)
# # ------------------------------
# def get_rag_answer(query):
#     from sentence_transformers import SentenceTransformer
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model = genai.GenerativeModel("models/gemini-1.5-flash")

#     embedder = SentenceTransformer("all-MiniLM-L6-v2")

#     q_emb = embedder.encode([query])

#     D, I = index.search(np.array(q_emb).astype(np.float32), 1)

#     score = float(D[0][0])
#     context = rag_texts[I[0][0]]
#     print(f"[DEBUG] RAG score: {score:.2f}")

#     if score < 1.0:  # lower distance → better match
#         response = f"Based on internal documentation: {context}"
#         return response, 0.9
#     else:
#         return None, 0.0

# # ------------------------------
# # Helper: Gemini (L3)
# # ------------------------------
# def get_gemini_answer(query):
#     try:
#         model = genai.GenerativeModel("gemini-pro")
#         response = model.generate_content(query)
#         return response.text
#     except Exception as e:
#         print("Gemini Error:", e)
#         return "Sorry, the system couldn't process your query right now."

# # ------------------------------
# # API Route
# # ------------------------------
# @app.route("/")
# def home():
#     return render_template("index.html")

# @app.route("/ask", methods=["POST"])
# def ask():
#     query = request.form["query"]

#     # 1️⃣ Try L1 (FAQ)
#     answer, level = get_faq_answer(query)

#     # 2️⃣ Try L2 (RAG)
#     if not answer:
#         answer, conf = get_rag_answer(query)
#         if conf > 0.5:
#             level = "L2"
#         else:
#             # 3️⃣ Fallback to L3 (Gemini)
#             answer = get_gemini_answer(query)
#             level = "L3"

#     return jsonify({"query": query, "answer": answer, "level": level})

# # ------------------------------
# # Run app
# # ------------------------------
# if __name__ == "__main__":
#     app.run(debug=True)




# from flask import Flask, render_template, request, jsonify
# import pickle
# import google.generativeai as genai
# from sklearn.metrics.pairwise import cosine_similarity
# import numpy as np
# import faiss
# import torch
# from sentence_transformers import SentenceTransformer

# # ---------------------------------------------------------
# # 1️⃣ Load stored FAQ data and vectorizer
# # ---------------------------------------------------------
# with open("faq_data.pkl", "rb") as f:
#     faq_data = pickle.load(f)

# if isinstance(faq_data, dict):
#     faq_df = faq_data["faq_df"]
#     vectorizer = faq_data["vectorizer"]
#     faq_vectors = faq_data["faq_vectors"]
# else:
#     faq_df, vectorizer, faq_vectors = faq_data

# # ---------------------------------------------------------
# # 2️⃣ Load RAG data and FAISS index
# # ---------------------------------------------------------
# with open("rag_data.pkl", "rb") as f:
#     rag_data = pickle.load(f)

# rag_texts = rag_data["texts"]
# rag_embeddings = rag_data["embeddings"]

# index = faiss.IndexFlatL2(rag_embeddings.shape[1])
# index.add(rag_embeddings.astype(np.float32))

# # ---------------------------------------------------------
# # 3️⃣ Configure Gemini API (Latest)
# # ---------------------------------------------------------
# Client = genai.Client(api_key="AIzaSyBip8596Lx9lsg_skZBtoCMbvjCiIwGe9U")

# def get_gemini_answer(query):
#     try:
#         # Choose a valid model name you discovered via list_models()
#         model_name = "gemini-2.5-flash"
#         response = client.generate(
#             model=model_name,
#             prompt=query,
#             max_tokens=256,
#             temperature=0.7
#         )
#         return response.text
#     except Exception as e:
#         print("Gemini Error:", e)
#         return "Sorry, the system couldn't process your query right now."
# # ---------------------------------------------------------
# # Initialize Flask app
# # ---------------------------------------------------------
# app = Flask(__name__)

# # ---------------------------------------------------------
# # Helper Function: FAQ (L1)
# # ---------------------------------------------------------
# def get_faq_answer(query):
#     query_vec = vectorizer.transform([query])
#     similarities = cosine_similarity(query_vec, faq_vectors).flatten()
#     best_idx = np.argmax(similarities)
#     best_score = similarities[best_idx]

#     print(f"[DEBUG] FAQ match score: {best_score:.2f}")
#     THRESHOLD = 0.65  # can be tuned

#     if best_score >= THRESHOLD:
#         return faq_df.iloc[best_idx]["answer"], "L1"
#     else:
#         return None, None

# # ---------------------------------------------------------
# # Helper Function: RAG (L2)
# # ---------------------------------------------------------
# def get_rag_answer(query):
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     embedder = SentenceTransformer("all-MiniLM-L6-v2", device=device)
#     q_emb = embedder.encode([query])

#     D, I = index.search(np.array(q_emb).astype(np.float32), 1)
#     score = float(D[0][0])
#     context = rag_texts[I[0][0]]
#     print(f"[DEBUG] RAG score (distance): {score:.2f}")

#     # Lower FAISS distance → better match
#     if score < 1.0:
#         response = f"Based on internal documentation: {context}"
#         return response, 0.9
#     else:
#         return None, 0.0

# # ---------------------------------------------------------
# # Helper Function: Gemini (L3)
# # ---------------------------------------------------------
# def get_gemini_answer(query):
#     try:
#         # ✅ Updated working model
#         model = genai.GenerativeModel("gemini-1.5-flash")
#         response = model.generate_content(query)
#         return response.text
#     except Exception as e:
#         print("Gemini Error:", e)
#         return "Sorry, the system couldn't process your query right now."

# # ---------------------------------------------------------
# # Flask Routes
# # ---------------------------------------------------------
# @app.route("/")
# def home():
#     return render_template("index.html")

# @app.route("/ask", methods=["POST"])
# def ask():
#     query = request.form["query"]

#     # Step 1: FAQ (L1)
#     answer, level = get_faq_answer(query)

#     # Step 2: RAG (L2)
#     if not answer:
#         answer, conf = get_rag_answer(query)
#         if conf > 0.5:
#             level = "L2"
#         else:
#             # Step 3: Gemini (L3)
#             answer = get_gemini_answer(query)
#             level = "L3"

#     return jsonify({"query": query, "answer": answer, "level": level})

# # ---------------------------------------------------------
# # Run Flask app
# # ---------------------------------------------------------
# if __name__ == "__main__":
#     app.run(debug=True)



from flask import Flask, render_template, request, jsonify
import pickle
import google.generativeai as genai # Used for configuration
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


with open("faq_data.pkl", "rb") as f:
    faq_data = pickle.load(f)

if isinstance(faq_data, dict):
    faq_df = faq_data["faq_df"]

    vectorizer = faq_data["vectorizer"] 
    faq_vectors = faq_data["faq_vectors"]
else:
    faq_df, vectorizer, faq_vectors = faq_data


with open("rag_data.pkl", "rb") as f:
    rag_data = pickle.load(f)

rag_texts = rag_data["texts"]
rag_embeddings = rag_data["embeddings"]

# Initialize FAISS index
index = faiss.IndexFlatL2(rag_embeddings.shape[1])
index.add(rag_embeddings.astype(np.float32))


genai.configure(api_key="AIzaSyBip8596Lx9lsg_skZBtoCMbvjCiIwGe9U") 



app = Flask(__name__)


def get_faq_answer(query):
    # This uses a Scikit-learn or similar vectorizer, not Gemini's API.
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, faq_vectors).flatten()
    best_idx = np.argmax(similarities)
    best_score = similarities[best_idx]

    print(f"[DEBUG] FAQ match score: {best_score:.2f}")
    THRESHOLD = 0.65  # can be tuned

    if best_score >= THRESHOLD:
        return faq_df.iloc[best_idx]["answer"], "L1"
    else:
        return None, None

# ---------------------------------------------------------
# Helper Function: RAG (L2)
# ---------------------------------------------------------
def get_rag_answer(query):

    embedder = SentenceTransformer("all-MiniLM-L6-v2", device=device) 
    
    # Encode the query
    q_emb = embedder.encode([query])

    # Search FAISS index
    D, I = index.search(np.array(q_emb).astype(np.float32), 1)
    score = float(D[0][0])
    context = rag_texts[I[0][0]]
    print(f"[DEBUG] RAG score (distance): {score:.2f}")

    if score < 1.0:
        response = f"Based on internal documentation: {context}"
        return response, 0.9
    else:
        return None, 0.0


def get_gemini_answer_llm(query):
    try:

        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(query)
        return response.text
    except Exception as e:
        print("Gemini Error:", e)
        return "Sorry, the system couldn't process your query right now."


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    query = request.form["query"]

    # Step 1: FAQ (L1)
    answer, level = get_faq_answer(query)

    # Step 2: RAG (L2)
    if not answer:
        answer, conf = get_rag_answer(query)
        if conf > 0.5:
            level = "L2"
        else:
            # Step 3: Gemini (L3)
            # Use the corrected function name
            answer = get_gemini_answer_llm(query) 
            level = "L3"

    return jsonify({"query": query, "answer": answer, "level": level})


if __name__ == "__main__":
    app.run(debug=True)
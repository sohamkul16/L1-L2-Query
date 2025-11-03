# import pickle
# from sentence_transformers import SentenceTransformer
# import faiss

# # ---------- Step 1: Create RAG context ----------
# rag_context = """
# AWS Integration:
# To integrate with AWS, configure your IAM role and set up credentials in the AWS CLI.
# Use boto3 for programmatic access. Ensure correct region selection for EC2 or S3 services.

# Authentication Flow:
# Our system uses OAuth2 for secure authentication.
# Tokens are refreshed automatically every 24 hours. If token expiry occurs, reauthenticate using the login API.

# Deployment:
# The software can be deployed using Docker containers or directly on AWS EC2 instances.
# Make sure to use the provided Dockerfile for a standardized setup.

# Monitoring:
# CloudWatch integration allows you to monitor server performance and error logs.
# You can also use Prometheus + Grafana for local monitoring setups.

# Backup and Recovery:
# Daily automatic backups are stored in encrypted form on AWS S3.
# Recovery can be triggered from the admin console in case of data loss.
# """

# # ---------- Step 2: Chunk text ----------
# chunks = [chunk.strip() for chunk in rag_context.split("\n\n") if chunk.strip()]

# # ---------- Step 3: Generate embeddings ----------
# embedder = SentenceTransformer('all-MiniLM-L6-v2')
# embeddings = embedder.encode(chunks)

# # ---------- Step 4: Build FAISS index ----------
# dimension = embeddings.shape[1]
# index = faiss.IndexFlatL2(dimension)
# index.add(embeddings)

# # ---------- Step 5: Save data ----------
# pickle.dump(embeddings, open("vector_store.pkl", "wb"))
# pickle.dump(chunks, open("rag_texts.pkl", "wb"))

# print("✅ RAG context and vector embeddings saved successfully.")



# import pickle
# from sklearn.feature_extraction.text import TfidfVectorizer

# # ---------- Step 1: Create sample RAG knowledge base ----------
# texts = [
#     "To integrate the software with AWS, use IAM roles and configure S3 for storage access.",
#     "The authentication flow uses JWT tokens that expire every 30 minutes for security.",
#     "For API integration, generate an API key in the developer console and set it in headers.",
#     "Ensure your firewall allows outgoing HTTPS connections on port 443 for cloud sync.",
#     "To improve query accuracy, retrain the model with more labeled technical queries.",
#     "RAG (Retrieval-Augmented Generation) combines local knowledge retrieval with generative AI for better responses.",
#     "The software supports integration with Google Cloud, Azure, and AWS using REST APIs.",
#     "If deployment fails, verify Docker installation and check for version compatibility.",
#     "Monitoring and logging are enabled via AWS CloudWatch or Grafana integration.",
#     "For multi-user environments, use PostgreSQL as a backend database for scalability."
# ]

# # ---------- Step 2: TF-IDF Embedding ----------
# vectorizer = TfidfVectorizer(stop_words="english")
# embeddings = vectorizer.fit_transform(texts)

# # ---------- Step 3: Save data ----------
# rag_data = {
#     "texts": texts,
#     "vectorizer": vectorizer,
#     "embeddings": embeddings  # <-- renamed from "X"
# }

# with open("rag_data.pkl", "wb") as f:
#     pickle.dump(rag_data, f)

# print("✅ RAG context and vector embeddings saved successfully.")





import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# --------------------------------------------------------
# Step 1: Define RAG Knowledge Base (technical context)
# --------------------------------------------------------
texts = [
    "To integrate with AWS, configure IAM roles and use the AWS SDK with secure credentials.",
    "Authentication flow involves JWT tokens, OAuth2, and session validation at the backend.",
    "Our API rate limit is 1000 requests per hour per account.",
    "Database backup runs automatically every 24 hours using cloud snapshots.",
    "Deployment can be automated using CI/CD pipelines like GitHub Actions or Jenkins.",
    "To improve app performance, enable caching and use asynchronous API calls.",
    "Data is encrypted in transit using HTTPS and at rest using AES-256 encryption.",
    "The support team can be reached 24/7 via the Help Desk or email.",
    "For mobile SDK integration, import the SDK module and initialize it with your API key.",
    "Logging is managed using ELK stack and can be monitored through the admin dashboard."
]

# --------------------------------------------------------
# Step 2: Generate Embeddings using SentenceTransformer
# --------------------------------------------------------
print("🔄 Generating RAG embeddings...")

# Force model to use CPU or GPU safely
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"

model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

# --------------------------------------------------------
# Step 3: Create FAISS index
# --------------------------------------------------------
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings.astype(np.float32))

# --------------------------------------------------------
# Step 4: Save RAG data for later use
# --------------------------------------------------------
rag_pack = {
    "texts": texts,
    "embeddings": embeddings,
    "dimension": dimension
}

with open("rag_data.pkl", "wb") as f:
    pickle.dump(rag_pack, f)

print("✅ RAG context and vector embeddings saved successfully.")
print(f"🧠 FAISS Index Dimension: {dimension}")

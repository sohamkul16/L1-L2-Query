# # build_faq.py
# import os
# import pickle
# import pandas as pd
# from sentence_transformers import SentenceTransformer

# os.makedirs("models", exist_ok=True)

# faq_csv = "sample_data/faq.csv"
# df = pd.read_csv(faq_csv)
# try:
#     df = pd.read_csv(faq_csv, on_bad_lines='skip')  # Skips problematic rows
#     print(f"✅ Loaded {len(df)} FAQ entries successfully.")
# except Exception as e:
#     print(f"❌ Error loading CSV: {e}")
# model = SentenceTransformer('all-MiniLM-L6-v2')

# questions = df['question'].tolist()
# answers = df['answer'].tolist()
# embeddings = model.encode(questions, convert_to_tensor=False)  # numpy arrays

# # Save tuple (faq_df, embeddings)
# with open("models/faq_data.pkl", "wb") as f:
#     pickle.dump((df, embeddings), f)

# print("Saved faq_data.pkl with", len(questions), "entries")


# import pandas as pd
# import pickle
# from sklearn.feature_extraction.text import TfidfVectorizer

# # ---------- Step 1: Create FAQ dataset ----------
# faq_data = {
#     "question": [
#         "How do I reset my password?",
#         "What should I do if my payment fails?",
#         "How to update my account information?",
#         "How to install the software?",
#         "How to contact technical support?",
#         "Can I get a refund for my purchase?",
#         "Why is my account locked?",
#         "How do I change my subscription plan?",
#         "How to report a bug?",
#         "Is my data safe on the cloud?"
#     ],
#     "answer": [
#         "To reset your password, go to the login page and click 'Forgot Password'. Follow the email instructions.",
#         "If your payment fails, please try again after some time or contact support with your transaction ID.",
#         "You can update your account details from the profile section after logging in.",
#         "Download the installer from the official website and follow the on-screen setup guide.",
#         "You can reach technical support via the Help section or email us at support@techassist.com.",
#         "Refunds are processed within 3–5 business days after a successful cancellation request.",
#         "Your account may be locked due to multiple failed login attempts. Please reset your password.",
#         "Go to your profile settings and choose a new subscription plan that fits your needs.",
#         "You can report a bug from the feedback page or through the Help menu inside the app.",
#         "Yes, your data is stored securely using encryption and cloud-based safety measures."
#     ]
# }

# # ---------- Step 2: Convert to DataFrame ----------
# df = pd.DataFrame(faq_data)

# # ---------- Step 3: TF-IDF Vectorization ----------
# vectorizer = TfidfVectorizer()
# X = vectorizer.fit_transform(df['question'])

# # ---------- Step 4: Save the data ----------
# faq_pack = {
#     "vectorizer": vectorizer,
#     "X": X,
#     "questions": df['question'].tolist(),
#     "answers": df['answer'].tolist()
# }

# pickle.dump(faq_pack, open("faq_data.pkl", "wb"))

# print("✅ FAQ data and vectorizer saved successfully as 'faq_data.pkl'")



import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------- Step 1: Create FAQ dataset ----------
faq_data = {
    "question": [
        "How do I reset my password?",
        "What should I do if my payment fails?",
        "How to update my account information?",
        "How to install the software?",
        "How to contact technical support?",
        "Can I get a refund for my purchase?",
        "Why is my account locked?",
        "How do I change my subscription plan?",
        "How to report a bug?",
        "Is my data safe on the cloud?"
    ],
    "answer": [
        "To reset your password, go to the login page and click 'Forgot Password'. Follow the email instructions.",
        "If your payment fails, please try again after some time or contact support with your transaction ID.",
        "You can update your account details from the profile section after logging in.",
        "Download the installer from the official website and follow the on-screen setup guide.",
        "You can reach technical support via the Help section or email us at support@techassist.com.",
        "Refunds are processed within 3–5 business days after a successful cancellation request.",
        "Your account may be locked due to multiple failed login attempts. Please reset your password.",
        "Go to your profile settings and choose a new subscription plan that fits your needs.",
        "You can report a bug from the feedback page or through the Help menu inside the app.",
        "Yes, your data is stored securely using encryption and cloud-based safety measures."
    ]
}

# ---------- Step 2: Convert to DataFrame ----------
df = pd.DataFrame(faq_data)

# ---------- Step 3: TF-IDF Vectorization ----------
vectorizer = TfidfVectorizer(stop_words="english")
faq_vectors = vectorizer.fit_transform(df["question"])

# ---------- Step 4: Save in a structured format ----------
faq_pack = {
    "faq_df": df,
    "vectorizer": vectorizer,
    "faq_vectors": faq_vectors
}

with open("faq_data.pkl", "wb") as f:
    pickle.dump(faq_pack, f)

print("✅ FAQ data and vectorizer saved successfully as 'faq_data.pkl'")

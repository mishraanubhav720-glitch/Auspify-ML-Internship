import pandas as pd
df = pd.read_csv("Task_1_Recommendation_System/Dataset.csv")
print(df.shape)
print(df.columns.tolist())
print(df.isnull().sum())
print(df.head(2))
df = df.dropna(subset=["title"])
df["title"] = df["title"].astype(str).str.strip()
df = df[df["title"] != ""]
df = df.drop_duplicates(subset=["title"], keep="first")
print("Cleaned shape:", df.shape)
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Load & Clean Data
df = pd.read_csv("Task_1_Recommendation_System/Dataset.csv")
df = df.dropna(subset=["title"]).copy()
df["title"] = df["title"].astype(str).str.strip()
df = df[df["title"] != ""]
df = df.drop_duplicates(subset=["title"], keep="first").reset_index(drop=True)

for col in ["type", "director", "cast", "listed_in", "description"]:
    if col in df.columns:
        df[col] = df[col].fillna("").astype(str)

# Step 2: Prepare content-related features & convert text to TF-IDF matrix
feature_cols = [c for c in ["type", "listed_in", "director", "cast", "description"] if c in df.columns]
df["tags"] = df[feature_cols].agg(" ".join, axis=1)

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["tags"])

# Step 3: Calculate content similarity scores (Cosine Similarity)
similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Map title -> index (case-insensitive lookup support)
title_to_index = pd.Series(df.index, index=df["title"].str.lower()).drop_duplicates()

# Step 4: Recommendation function
def recommend(title, top_n=5):
    key = title.strip().lower()
    if key not in title_to_index:
        return f"'{title}' dataset mein nahi mila."
    
    idx = title_to_index[key]
    if isinstance(idx, pd.Series):
        idx = idx.iloc[0]

    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    top_matches = [s for s in scores if s[0] != idx][:top_n]

    results = []
    for i, score in top_matches:
        row = df.iloc[i]
        results.append({
            "title": row["title"],
            "type": row["type"] if "type" in df.columns else "",
            "listed_in": row["listed_in"] if "listed_in" in df.columns else "",
            "similarity_score": round(float(score), 4)
        })
    return pd.DataFrame(results)

# Test recommendations on first title in dataset
sample_title = "Midnight Mass"
print(f"\nRecommendations for '{sample_title}':")
print(recommend(sample_title, top_n=5))

# Step 5: Simple evaluation (genre/category overlap in top-N recommendations)
def evaluate_recommendations(sample_size=20, top_n=5):
    if "listed_in" not in df.columns:
        return "Evaluation ke liye 'listed_in' column zaroori hai."
    
    overlaps = []
    limit = min(sample_size, len(df))
    for i in range(limit):
        base_genres = set(g.strip().lower() for g in df.loc[i, "listed_in"].split(",") if g.strip())
        if not base_genres:
            continue
        scores = sorted(enumerate(similarity_matrix[i]), key=lambda x: x[1], reverse=True)
        top_indices = [idx for idx, _ in scores if idx != i][:top_n]
        
        hit_count = 0
        for rec_idx in top_indices:
            rec_genres = set(g.strip().lower() for g in df.loc[rec_idx, "listed_in"].split(",") if g.strip())
            if base_genres.intersection(rec_genres):
                hit_count += 1
        overlaps.append(hit_count / max(len(top_indices), 1))
    
    avg_precision_at_k = sum(overlaps) / max(len(overlaps), 1)
    return round(avg_precision_at_k, 4)

print(f"\nAverage Genre Overlap (Precision@5 on sample): {evaluate_recommendations(sample_size=20, top_n=5)}")
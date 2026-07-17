from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

# --- Sentences grouped by topic ---
sentences = [
    # Topic 1: Python
    "How to build a data pipeline in Python",
    "Best practices for Python API development",
    "Python programming tips and tricks",
    "Advanced Python debugging techniques",
    # Topic 2: Cooking
    "The ultimate guide to making homemade pasta",
    "How to cook a delicious Moroccan tagine",
    "Easy weeknight dinner recipes",
    "The science behind perfect baking",
    # Topic 3: Music
    "The evolution of jazz music in the 20th century",
    "Top 10 Rock albums of the 1990s",
    "Understanding the impact of classical music on modern compositions",
    "The rise of electronic music and its influence on pop culture",
    # Topic 4: Video Games
    "The history of video game consoles",
    "A guide to the best indie games of 2021",
    "How to improve your skills in competitive gaming",
    "The impact of storytelling in video games",
]

embeddings = model.encode(sentences)

# Defining 5 test queries - some matching, some ambiguous.

queries = [
    "How do I create a REST API in Python?",  # Matches Topic 1 | Matching
    "What's the best way to make a cake?",  # Matches Topic 2 | Ambiguous
    "What's a good song to listen to?",  # Matches Topic 3 | Ambiguous
    "How can I improve my skills as a professional gamer?",  # Matches Topic 4 | Matching
    "How can I make a Moroccan chicken dish?",  # Matches Topic 2 | Matching
]

for query in queries:
    query_emb = model.encode(query)
    scores = util.cos_sim(query_emb, embeddings)[0]
    print(f"\nQuery: {query}")
    for threshold in [0.3, 0.5, 0.7]:
        print(f"\n    Threshold {threshold}: {len([score for score in scores if score >= threshold])} results")
        for idx, score in sorted(enumerate(scores), key=lambda x: x[1], reverse=True):
            if score >= threshold:
                print(f"    [{score:.4f}] {sentences[idx]}")
        missed = [(idx, score) for idx, score in enumerate(scores) if 0.3 <= score < threshold]
        if missed:
            print(f"\n    Missed {len(missed)} relevant results below strict thresholds:")
            for idx, score in sorted(missed, key=lambda x: x[1], reverse=True):
                print(f"    [{score:.4f}] {sentences[idx]}")


from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

# 1. Load the embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# 2. Prepare three sample sentences
sentences = [
    "Find me a hotel in Japan.",
    "Where can I stay when visiting Japan?",
    "I want to book a flight to Switzerland."
]


# 3. Convert sentences into embeddings
embeddings = model.encode(sentences)


# 4. Display the results
print("\nEmbedding generation successful!")

print("Number of sentences:", len(sentences))

print("Embedding dimensions:", embeddings.shape)

for i, embedding in enumerate(embeddings):

    print(f"\nSentence {i+1}: {sentences[i]}")

    print("Vector:", embedding)

    print("Number of numerical values:", len(embedding))


# 5. Compare semantic similarity
similarity = cos_sim(embeddings, embeddings)

print("\nSimilarity Matrix:\n")

print(similarity)

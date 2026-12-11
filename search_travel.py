
from sentence_transformers import SentenceTransformer
import chromadb


# ==========================================
# 1. LOAD THE EMBEDDING MODEL
# ==========================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# ==========================================
# 2. CONNECT TO EXISTING DATABASE
# ==========================================

client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_collection(
    name="travel_knowledge"
)

print("Connected to Travel Knowledge Database!")

print("Total records:", collection.count())


# ==========================================
# 3. ASK A QUESTION
# ==========================================

question = "Suggest scenic mountain destinations for tourists"

print("\nSearching for:", question)


# ==========================================
# 4. CONVERT QUESTION INTO EMBEDDING
# ==========================================

question_embedding = model.encode(
    question
).tolist()


# ==========================================
# 5. SEARCH CHROMADB
# ==========================================

results = collection.query(
    query_embeddings=[question_embedding],
    n_results=5
)


# ==========================================

# 6. CHECK RELEVANCE BEFORE DISPLAYING RESULTS
# ==========================================


DISTANCE_THRESHOLD = 0.65

best_distance = results["distances"][0][0]

print("\nChecking relevance...")

if best_distance > DISTANCE_THRESHOLD:

    print("Sorry, I could not find sufficiently relevant information")
    print("in the Travel Knowledge Database.")
    print("Best matching distance:", round(best_distance, 3))

else:

    print("\nRelevant travel information found:\n")

    for i in range(len(results["ids"][0])):

        distance = results["distances"][0][i]

        if distance <= DISTANCE_THRESHOLD:

            print(f"RESULT {i+1}")
            print("ID:", results["ids"][0][i])
            print("Section:", results["metadatas"][0][i]["section"])
            print("Page:", results["metadatas"][0][i]["page"])
            print("Distance:", round(distance, 3))
            print("Content:", results["documents"][0][i])
            print("-" * 70)

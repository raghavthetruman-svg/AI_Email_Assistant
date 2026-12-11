
from sentence_transformers import SentenceTransformer
import chromadb

from ingest import extract_text_from_pdf, PDF_PATH


# ==========================================
# 1. LOAD THE EMBEDDING MODEL
# ==========================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# ==========================================
# 2. EXTRACT PARAGRAPH CHUNKS
# ==========================================

print("\nReading travel corpus...")

chunks = extract_text_from_pdf(PDF_PATH)

print("Total chunks extracted:", len(chunks))


# ==========================================
# 3. GENERATE EMBEDDINGS
# ==========================================

print("\nGenerating embeddings...")

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("\nEmbedding generation completed!")

print("Number of embeddings:", len(embeddings))
print("Dimensions per embedding:", embeddings.shape[1])


# ==========================================
# 4. CONNECT TO CHROMADB
# ==========================================

print("\nConnecting to ChromaDB...")

client = chromadb.PersistentClient(
    path="chroma_db"
)


# ==========================================
# 5. CREATE OR ACCESS COLLECTION
# ==========================================

collection = client.get_or_create_collection(
    name="travel_knowledge",
    metadata={"hnsw:space": "cosine"}
)

print("Collection ready:", collection.name)


# ==========================================
# 6. PREPARE METADATA
# ==========================================

ids = [chunk["id"] for chunk in chunks]

metadatas = [
    {
        "section": chunk["section"],
        "page": chunk["page"],
        "source": "travel_corpus"
    }
    for chunk in chunks
]


# ==========================================
# 7. STORE EVERYTHING IN CHROMADB
# ==========================================

print("\nStoring embeddings in ChromaDB...")

# Remove older records from this corpus
collection.delete(
    where={"source": "travel_corpus"}
)

collection.upsert(
    ids=ids,
    embeddings=embeddings.tolist(),
    documents=texts,
    metadatas=metadatas
)

print("\nSuccessfully stored embeddings!")


# ==========================================
# 8. VERIFY STORAGE
# ==========================================

print("\nVerifying ChromaDB storage...")

print("Total records stored:", collection.count())

print("\nDatabase sample:")

sample = collection.get(
    limit=3,
    include=["documents", "metadatas"]
)

for i in range(len(sample["ids"])):

    print("\nID:", sample["ids"][i])

    print("Section:", sample["metadatas"][i]["section"])

    print("Page:", sample["metadatas"][i]["page"])

    print("Document:", sample["documents"][i][:200])

    print("-" * 60)


print("\nTravel knowledge database is ready!")

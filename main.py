
import ollama
import chromadb

# ==========================================
# 1. INITIALIZE OLLAMA
# ==========================================

client = ollama.Client()

LLM_MODEL = "llama3.2:3b"
EMBED_MODEL = "nomic-embed-text"

# ==========================================
# 2. LOAD PERSONAL INFORMATION
# ==========================================

with open("details.txt", "r", encoding="utf-8") as file:
    text = file.read()

print("Personal information loaded successfully!")

# ==========================================
# 3. SPLIT TEXT INTO CHUNKS
# ==========================================

def split_text(text, chunk_size=700, overlap=100):

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size
        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


chunks = split_text(text)

print("Total chunks created:", len(chunks))

# ==========================================
# 4. INITIALIZE CHROMADB
# ==========================================

db = chromadb.PersistentClient(path="./personal_db")

collection_name = "personal_information"

try:
    collection = db.get_collection(collection_name)

except Exception:
    collection = db.create_collection(collection_name)

# ==========================================
# 5. GENERATE AND STORE EMBEDDINGS
# ==========================================

if collection.count() == 0:

    print("Generating embeddings...")

    for i, chunk in enumerate(chunks):

        response = client.embed(
            model=EMBED_MODEL,
            input=chunk
        )

        embedding = response["embeddings"][0]

        collection.add(
            ids=[str(i)],
            documents=[chunk],
            embeddings=[embedding]
        )

    print("Information stored in ChromaDB!")

else:
    print("Existing personal database loaded!")

# ==========================================
# 6. GREETING DETECTION
# ==========================================

def is_greeting(query):

    greetings = [
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening"
    ]

    return query.lower().strip() in greetings


# ==========================================
# 7. RETRIEVE RELEVANT INFORMATION
# ==========================================

def retrieve_context(query):

    response = client.embed(
        model=EMBED_MODEL,
        input=query
    )

    query_embedding = response["embeddings"][0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(3, collection.count())
    )

    context = "\n\n".join(results["documents"][0])

    return context


# ==========================================
# 8. GENERATE AI RESPONSE
# ==========================================

def generate_answer(query, context):

    response = client.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": """
You are a personal AI assistant.

Answer questions using ONLY the provided personal knowledge base.

STRICT RULES:

1. Never invent personal information.
2. Never make unsupported assumptions.
3. If information is unavailable, clearly say so.
4. Preserve uncertainty from the knowledge base.
5. Do not treat conflicting information as confirmed.
6. Do not combine information from unrelated projects.
7. Distinguish information from the resume and portfolio
   whenever the source is identifiable.
8. Do not assume the user's current academic year.
9. Answer naturally, clearly and directly.
10. Do not repeat the entire personal profile unless asked.
                """
            },
            {
                "role": "user",
                "content": f"""
PERSONAL KNOWLEDGE BASE:

{context}

QUESTION:

{query}

Provide a clear and accurate answer.
                """
            }
        ]
    )

    return response["message"]["content"]


# ==========================================
# 9. MAIN CHATBOT LOOP
# ==========================================

print("\n" + "=" * 50)
print("       PERSONAL AI CHATBOT")
print("=" * 50)
print("Type 'exit' to stop the chatbot.")

while True:

    query = input("\nYou: ").strip()

    if not query:
        continue

    if query.lower() in ["exit", "quit"]:
        print("\nAI: Goodbye! Have a great day.")
        break

    # Handle greetings separately
    if is_greeting(query):

        print("\nAI: Hello! I'm your personal AI assistant. How can I help you?")
        continue

    try:

        print("\nAI: Thinking...")

        # Retrieve relevant information
        context = retrieve_context(query)

        # Generate answer
        answer = generate_answer(query, context)

        print("\nAI:", answer)

    except Exception as e:

        print("\nError:", str(e))

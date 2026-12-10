
import ollama
import chromadb

# Connect to Ollama
client = ollama.Client()

LLM_MODEL = "llama3.2:3b"
EMBED_MODEL = "nomic-embed-text"

# Connect to existing ChromaDB
db = chromadb.PersistentClient(path="./personal_db")

collection = db.get_collection(
    name="personal_information"
)


def is_greeting(query):

    greetings = [
        "hi", "hello", "hey",
        "good morning",
        "good afternoon",
        "good evening"
    ]

    return query.lower().strip() in greetings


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

    return "\n\n".join(results["documents"][0])


def generate_answer(query, context):

    response = client.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": """
You are a personal AI assistant.

Answer using only the provided personal knowledge base.

Rules:
1. Never invent personal information.
2. Preserve uncertainty.
3. Do not make unsupported assumptions.
4. Do not merge unrelated projects.
5. If information is unavailable, say so.
6. Answer naturally and clearly.
"""
            },
            {
                "role": "user",
                "content": f"""
Personal information:
{context}

Question: {query}
"""
            }
        ]
    )

    return response["message"]["content"]


def ask_personal_chatbot(query):

    if is_greeting(query):
        return "Hello! I'm your personal AI assistant. How can I help you?"

    context = retrieve_context(query)

    if not context:
        return "I don't have that information in my knowledge base."

    return generate_answer(query, context)

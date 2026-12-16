import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Test 1: Gemini Embeddings (matched to 1024 dims for seamless swap with Titan V2)
embed_res = client.models.embed_content(
    model=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
    contents="Hello Gemini API",
    config=types.EmbedContentConfig(output_dimensionality=1024),
)
print("Embedding dimension:", len(embed_res.embeddings[0].values))

# Test 2: Gemini Chat
chat_res = client.models.generate_content(
    model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
    contents="Explain RAG in one sentence.",
    config=types.GenerateContentConfig(max_output_tokens=200),
)
print("Gemini Response:", chat_res.text)
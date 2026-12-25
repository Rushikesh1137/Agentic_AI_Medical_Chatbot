from functools import lru_cache
from pinecone import Pinecone, ServerlessSpec
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from App.Config import settings

@lru_cache()
def clients():
    if not settings.google_api_key or not settings.pinecone_api_key:
        raise ValueError("API keys are not set in the environment variables.")
    return GoogleGenerativeAIEmbeddings(
    api_key=settings.google_api_key,
    model=settings.google_embedding_model,
    output_dimensionality=1536,
), Pinecone(api_key=settings.pinecone_api_key)



def ensure_index():
    _, pc = clients()
    if not pc.has_index(settings.pinecone_index):
        pc.create_index(name=settings.pinecone_index, dimension=1536, metric='cosine', spec=ServerlessSpec(cloud='aws', region='us-east-1'))
    return pc.Index(settings.pinecone_index)


def embed(texts):
    ai, _ = clients()
    return ai.embed_documents(texts)

def search_kb(query, top_k=5):
    index = ensure_index()
    ai, _ = clients()
    vector = ai.embed_query(query)
    result = index.query(vector=vector, top_k=top_k, include_metadata=True)
    return [{'page': m.metadata.get('page'), 'text': m.metadata.get('text',''), 'score': round(m.score,3), 'source': 'Gale Encyclopedia (2002)'} for m in result.matches if m.score >= 0.30]
import os

from dotenv import load_dotenv

load_dotenv()

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    google_api_key: str = ''
    pinecone_api_key: str = ''
    tavily_api_key: str = ''
    pinecone_index: str = 'medical-chatbot'
    google_generative_ai_model: str = 'gemini-3.5-flash-lite'
    google_embedding_model: str = 'gemini-embedding-2'
    google_vision_model: str = 'gemini-3.5-flash-lite'
    api_token: str = ''
    allowed_origins: str = 'http://localhost:8000, http://127.0.0.1:8000'
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')


settings = Settings()
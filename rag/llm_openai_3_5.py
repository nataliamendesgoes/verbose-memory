import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv


load_dotenv()

def load_openai_llm():
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        raise ValueError("Chave OPENAI_API_KEY não encontrada no .env")

    llm = ChatOpenAI(
        temperature=0.2,
        model_name="gpt-3.5-turbo",
        openai_api_key=openai_key,
        max_tokens=500,
    )
    return llm

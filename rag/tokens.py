# rag/tokens.py
from transformers import AutoTokenizer
import tiktoken  
import google.generativeai as genai

def contar_tokens(texto: str, model_id: str, modelo_tipo: str = "huggingface", resposta_api=None):
    if modelo_tipo == "openai":
        encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
        total_tokens = len(encoding.encode(texto))
        return total_tokens

    elif modelo_tipo == "gemini":
        if resposta_api and hasattr(resposta_api, 'prompt_feedback') and hasattr(resposta_api, 'usage_metadata'):
            return resposta_api.usage_metadata.total_token_count
        else:
            return None

    elif modelo_tipo == "huggingface":
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            tokens = tokenizer.encode(texto)
            return len(tokens)
        except Exception as e:
            print("Erro ao contar tokens (HF):", e)
            return None

    else:
        print("Tipo de modelo não reconhecido para contagem de tokens.")
        return None

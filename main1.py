from rag.llm_qwen import load_qwen_llm
from rag.retriever import carregar_index
from rag.rag_pippeline import build_rag_chain
from rag.llm_tiny import load_tinyllama_llm 
from rag.llm_phi import load_phi_llm
from rag.llm_qwen1 import load_qwen1_llm 
from rag.llm_gemma import load_gemma_llm
from rag.llm_gemini import load_gemini_llm
from rag.llm_openai_3_5 import load_openai_llm
from rag.tokens import contar_tokens
from rag.processadiretexto import formatar_resposta
import time
from langchain.callbacks.base import BaseCallbackHandler
from typing import Any, Dict

class TokenUsageCallback(BaseCallbackHandler):
    """Callback para capturar o uso de tokens da resposta do LLM."""
    def __init__(self):
        super().__init__()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def on_llm_end(self, response, **kwargs: Any) -> None:
        """Extrai o uso de tokens dos metadados da resposta."""
        token_usage = response.llm_output.get("token_usage", {})
        if token_usage:
            self.prompt_tokens = token_usage.get("prompt_token_count", 0)
            self.completion_tokens = token_usage.get("candidates_token_count", 0)
            self.total_tokens = token_usage.get("total_token_count", 0)

def main():
    token_callback = TokenUsageCallback()
    inicio= time.time()
    modelo = "google/gemma-1.1-2b-it"
    modelo_tipo = "huggingface"
    #llm = load_qwen_llm()
    #llm= load_tinyllama_llm() 
    #llm = load_phi_llm()
    #llm = load_qwen1_llm() 
    #llm = load_gemma_llm()
    llm = load_gemini_llm()
    #llm = load_openai_llm()
    retriever = carregar_index().as_retriever()
    rag = build_rag_chain(llm, retriever)

    #pergunta = "What is the structure of a BDI agent's plan?"
    pergunta = "What is an intention in a BDI agent?"
    if modelo_tipo == "gemini":

        resposta = rag.invoke(
            {"query": pergunta}, 
            config={"callbacks": [token_callback]}
        )
        
        total_tokens = token_callback.total_tokens
        resposta_texto = resposta["result"]
        resposta_formatada = formatar_resposta(resposta_texto)

        print("Resposta:\n", resposta_formatada)

    elif modelo_tipo=="huggingface":
        resposta = rag.invoke(pergunta)
        resposta_formatada = formatar_resposta(resposta["result"])
        total_tokens = contar_tokens(
            pergunta + "\n" + resposta["result"], 
            modelo,
            modelo_tipo= "huggingface"
        )
        print("Resposta:\n", resposta_formatada)
    else:
        resposta = rag.invoke(pergunta)
        resposta_formatada = formatar_resposta(resposta["result"])
        total_tokens = contar_tokens(
            pergunta + "\n" + resposta["result"], 
            modelo,
            modelo_tipo = "openai"
        )
        print("Resposta:\n", resposta_formatada)


    if total_tokens is not None:
        print(f"\nTokens usados na pergunta: {total_tokens}")
    else:
        print("\nNão foi possível contar tokens para este modelo.")

    fim = time.time()
    tempo_segundos = (fim - inicio)/60
    print(f"Tempo de resposta: {tempo_segundos:.2f} minutos")

if __name__ == "__main__":
    main()
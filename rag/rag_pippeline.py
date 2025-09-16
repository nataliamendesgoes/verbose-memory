# rag/rag_pipeline.py
from langchain.chains import RetrievalQA
from langchain.vectorstores.base import VectorStoreRetriever
from langchain_core.language_models import BaseLanguageModel
from langchain.prompts import PromptTemplate


def build_rag_chain(
    llm: BaseLanguageModel,
    vectorstore_retriever: VectorStoreRetriever
):
    """
    Monta uma cadeia RAG com o LLM e o retriever fornecidos,
    usando um PromptTemplate personalizado para conceitos BDI.
    """
    prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
        Você é um assistente treinado com os conceitos de agentes BDI (Crença-Desejo-Intenção).
        Sua função é responder diretamente, com explicações claras e objetivas, com base apenas no contexto fornecido abaixo. 
        Utilize o contexto fornecido para criar o texto.
        Evite repetir frases ou ideias. Não invente informações. Foque em transmitir o conteúdo essencial da documentação. 
        Não utilize links e instruções que não contenham nenhum contexto fornecido.
        Seja curto. Foque apenas na pergunta feita.
        Forneça apenas a resposta final, sem seu processo de raciocínio.

        Contexto:
        {context}

        Pergunta:
        {question}

        Resposta:
        """
        )

    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore_retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt}
    )

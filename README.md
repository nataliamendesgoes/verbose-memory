# Comparações de LLMs com RAG para o aprendizado de conceitos de agente BDI

Este repositório contém os experimentos e materiais do artigo apresentado no **WEIT 2025**:  
**“Comparações de LLMs com RAG para o aprendizado de conceitos de agente BDI”**

## Descrição

O projeto implementa e compara diferentes **LLMs** integrados à técnica de **Retrieval-Augmented Generation (RAG)** para facilitar o aprendizado dos conceitos do paradigma **BDI (Belief–Desire–Intention)**.  

- 📚 Base de conhecimento construída a partir do livro *“Intention, Plans, and Practical Reason”* (Michael Bratman).  
- 🔎 Busca semântica com **FAISS** e embeddings `BAAI/bge-base-en-v1.5`.  
- ⚙️ Integração com **LangChain** para construção do pipeline RAG.  
- 🤖 Avaliação de diferentes LLMs (open source e proprietários).  

## ⚡ Instalação

Clone o repositório:

```bash
git clone https://github.com/nataliamendesgoes/verbose-memory.git
cd SEU_REPOSITORIO
```


Instale as dependências:

```bash
pip install -r requirements1.txt
```

> **Requisito:** Python 3.13+

---

## ▶️ Execução

Para rodar os experimentos:

```bash
python -c "from rag.retriever import criar_index; criar_index()"
```

Para testar a main:

```bash
python main1.py
```



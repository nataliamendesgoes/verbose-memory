# rag/llm_gemma.py
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import os
from dotenv import load_dotenv

def load_gemma_llm():
    load_dotenv()  

    model_id = "google/gemma-1.1-2b-it"
    token = os.getenv("HUGGINGFACE_HUB_TOKEN")

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        device_map="auto",
        token=token
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=500,
        do_sample=True,
        temperature=0.2,
        repetition_penalty=1.2,
        top_p=0.95
    )

    return HuggingFacePipeline(pipeline=pipe)

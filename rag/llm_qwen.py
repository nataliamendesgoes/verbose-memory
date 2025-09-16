# rag/llm_qwen.py
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch


def load_qwen_llm():
    model_id = "Qwen/Qwen3-8B"

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )

    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=600,
        do_sample=True,
        temperature=0.2,
        top_p=0.9,
        repetition_penalty=1.2, 
        eos_token_id=tokenizer.eos_token_id
    )

    return HuggingFacePipeline(pipeline=generator)

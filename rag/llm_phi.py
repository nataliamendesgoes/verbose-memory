
from langchain_huggingface import HuggingFacePipeline

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

def load_phi_llm():
    model_id = "Qwen/Qwen3-8B"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        device_map="auto"
    )

    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=500,
        do_sample= False,
        temperature=0.2,
        top_p=0.95, 
        repetition_penalty=1.2, 
        eos_token_id=tokenizer.eos_token_id
    )

    return HuggingFacePipeline(pipeline=generator)

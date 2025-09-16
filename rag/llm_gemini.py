import google.generativeai as genai
from langchain_core.language_models.llms import LLM
from typing import List, Optional, Any
from pydantic import Field
from langchain_core.outputs import LLMResult, Generation

class GeminiLLM(LLM):
    model_name: str = "models/gemini-1.5-flash"
    api_key: str = Field(default="", exclude=True)
    generation_config: dict = Field(default_factory=dict)
    model: Any = None

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(self.model_name)
        
        self.generation_config = {
            "temperature": 0.2,
            "top_p": 0.95,
            "max_output_tokens": 500,
        }

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs: Any) -> str:
        """
        Uma implementação simples do _call que reutiliza a lógica do _generate.
        """
        result = self._generate(prompts=[prompt], stop=stop, **kwargs)
        return result.generations[0][0].text

    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResult:
        """
        Executa a chamada para a API Gemini e retorna o resultado completo.
        """
        prompt = prompts[0]
        
        response = self.model.generate_content(
            prompt,
            generation_config=self.generation_config
        )

        text = response.text.strip()
        usage_metadata = response.usage_metadata
        token_info = {
            "prompt_token_count": usage_metadata.prompt_token_count,
            "candidates_token_count": usage_metadata.candidates_token_count,
            "total_token_count": usage_metadata.total_token_count,
        }

        generations = [[Generation(text=text, generation_info={"token_usage": token_info})]]
        llm_output = {"token_usage": token_info}
        
        return LLMResult(generations=generations, llm_output=llm_output)

    @property
    def _llm_type(self) -> str:
        return "google-gemini"


def load_gemini_llm():
    import os
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Chave da API Gemini não encontrada no .env")

    return GeminiLLM(api_key=api_key)
import os
from deepeval.models.base_model import DeepEvalBaseLLM
from perplexity import Perplexity
import asyncio

class PerplexityModel(DeepEvalBaseLLM):
    def __init__(self, model: str = "sonar"):
        self.api_key = os.getenv("PERPLEXITY_API_KEY")
        self.client = Perplexity(api_key=self.api_key)
        self.model_name = model

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content # type: ignore
    
    def get_model_name(self) -> str:
            return f"perplexity/{self.model_name}"

    def load_model(self) -> "DeepEvalBaseLLM":
        if self.client is None:
            self.client = Perplexity(api_key=self.api_key)
        return self

    async def a_generate(self, prompt: str) -> str:
        self.load_model()

        # Perplexity SDK синхронный -> оборачиваем
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
            )
        )

        return response.choices[0].message.content #type: ignore

import pytest
from deepeval_modules.perplexity_model import PerplexityModel

@pytest.fixture(scope="session")
def judge_llm():
    """
    Фикстура, предоставляющая LLM для ОЦЕНКИ ответов.
    Используется всеми тестами DeepEval.
    """
    return PerplexityModel()

@pytest.fixture(scope="session")
def generator_llm():
    """
    Фикстура, предоставляющая LLM для ГЕНЕРАЦИИ ответов.
    Используется всеми тестами DeepEval.
    """
    return PerplexityModel()

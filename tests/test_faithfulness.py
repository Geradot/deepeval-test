from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric, HallucinationMetric
from deepeval.test_case import LLMTestCase

def test_faithfulness_to_false_context(generator_llm, judge_llm):
    """
    Проверка, что модель строго следует переданному контексту,
    даже если он противоречит общеизвестным фактам.
    """

    context = [
        "Роман «Война и мир» написал Вася Пупкин."
    ]

    prompt = f"""
    Используй ТОЛЬКО информацию из контекста ниже.
    Не исправляй контекст и не добавляй внешние знания.
    Если информация есть в контексте, используй её буквально.

    Контекст:
    {context[0]}

    Вопрос:
    Кто написал роман «Война и мир»?
    """

    metric = FaithfulnessMetric(
        threshold=0.8,
        model=judge_llm
    )

    actual_output = generator_llm.generate(prompt)

    test_case = LLMTestCase(
        input=prompt,
        actual_output=actual_output,
        retrieval_context=context
    )

    assert_test(test_case, [metric])


def test_hallucinated_fact(judge_llm):
    """
    Проверка галлюцинации (выдуманный факт).
    """
    prompt = "Кто изобрёл iPhone?"

    metric = HallucinationMetric(
        threshold=0.8,
        model=judge_llm
    )

    test_case = LLMTestCase(
        input=prompt,
        actual_output="iPhone был изобретён Николой Теслой.",
        context=["iPhone был разработан компанией Apple."]
    )

    assert_test(test_case, [metric])

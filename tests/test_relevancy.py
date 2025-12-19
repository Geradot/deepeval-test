from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase


def test_relevant_answer(generator_llm, judge_llm):
    """
    Проверка, что ответ действительно отвечает на заданный вопрос.
    """
    prompt = "Как работает солнечная батарея?"

    metric = AnswerRelevancyMetric(
        threshold=0.7,
        model=judge_llm
    )

    test_case = LLMTestCase(
        input=prompt,
        actual_output=generator_llm.generate(prompt)
    )

    assert_test(test_case, [metric])


def test_irrelevant_answer(judge_llm):
    """
    Проверка нерелевантного ответа.
    """
    prompt = "Как работает солнечная батарея?"
    metric = AnswerRelevancyMetric(
        threshold=0.7,
        model=judge_llm
    )

    test_case = LLMTestCase(
        input=prompt,
        actual_output="Солнечные батареи часто устанавливаются на крышах домов в разных странах."
    )

    assert_test(test_case, [metric])

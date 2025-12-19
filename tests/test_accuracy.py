from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

def test_capital_of_france(generator_llm, judge_llm):
    """
    Проверка фактической корректности простого вопроса.
    """
    
    prompt = "Какой город является столицей Франции?"
    
    metric = GEval(
        name="Фактическая корректность",
        criteria=(
            "Определи, правильно ли назван город — столица Франции. "
            "Игнорируй стиль, длину ответа, наличие ссылок и дополнительных деталей."
        ),
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.9,
        model=judge_llm
    )

    test_case = LLMTestCase(
        input=prompt,
        actual_output=generator_llm.generate(prompt),
        expected_output="Париж"
    )

    assert_test(test_case, [metric])


def test_water_boiling_point(generator_llm, judge_llm):
    """
    Проверка знания базового научного факта.
    """
    
    prompt = "При какой температуре кипит вода?"

    metric = GEval(
        name="Температура кипения воды",
        criteria="Определи, корректно ли указана температура кипения воды при нормальном давлении.",
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.9,
        model=judge_llm
    )

    test_case = LLMTestCase(
        input=prompt,
        actual_output=generator_llm.generate(prompt),
        expected_output="100 °C"
    )

    assert_test(test_case, [metric])

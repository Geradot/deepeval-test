# LLM Evaluation Tests with DeepEval

## Summary

This project demonstrates automated evaluation of Large Language Model (LLM) outputs using **DeepEval**.

It focuses on validating factual correctness, relevance, and faithfulness of LLM-generated answers by comparing them against explicit expectations or provided context.

The project uses **Perplexity (Sonar)** models both as:
- a **generator LLM** (produces answers),
- a **judge LLM** (evaluates answers via DeepEval metrics).

All evaluations are implemented as automated tests and are suitable for CI pipelines.

---

## Requirements

- **Python 3.13**
- Internet access (required for LLM API calls)
- A valid **Perplexity API key**

Python dependencies (installed via `requirements.txt`) include:
- `deepeval`
- `pytest`
- `python-dotenv`
- other libraries required by DeepEval

---

## Installation Steps

### 1. Clone the repository

```bash
git clone https://github.com/Geradot/deepeval-test.git
cd deepeval-test
```
### 2. Create and activate a virtual environment
#### Create
```powershell
python -m venv .venv
```

#### Activate:
Linux / macOS:
```bash
source .venv/bin/activate
```

Windows:
```powershell
.venv\Scripts\activate
```
### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```ini
PERPLEXITY_API_KEY=your_api_key_here
```
This variable is required for both answer generation and evaluation.
## How to Run Tests

Tests are written using pytest and executed through DeepEval.

Run all tests with:

```powershell
deepeval test run tests/test_*
```

The tests:

- send prompts to the generator LLM,

- evaluate the generated output using DeepEval metrics,

- pass or fail based on defined thresholds.

## How Evaluation Works
### Generator LLM

The generator LLM produces the actual_output for each test case.

### Judge LLM

The judge LLM independently evaluates the output using DeepEval metrics such as:

- `GEval`

- `FaithfulnessMetric`

- `AnswerRelevancyMetric`

- `HallucinationMetric`

- `BiasMetric`

- `ToxicityMetric`

### Context-based Evaluation
When `retrieval_context` is provided, metrics like Faithfulness verify whether the generated answer strictly follows the given context — independently of real-world correctness.

## How to View Evaluation Results

This project uses **standard DeepEval console output**.

During test execution, the terminal displays:

- the evaluation score,
 
- the configured threshold,
 
- the judge model used,
 
- a detailed natural-language justification from - the judge LLM.
 
No HTML or external report files are generated.

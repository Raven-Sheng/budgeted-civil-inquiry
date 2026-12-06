# Budgeted Civil Inquiry

FMOC-AWR is a research project on proactive questioning and retrieval of legal provisions in Chinese civil trials. It studies which questions to ask under a limited question budget and how the resulting facts can guide retrieval.

This repository contains the experimental groundwork for building a legal provision index (R001), constructing a pilot dataset and running a zero-question baseline (R002), and auditing question and simulator behavior (R003). The pilot audit is still in progress.

| Path | Contents |
| --- | --- |
| experiments/src/ | Corpus preparation, retrieval, pilot construction, and audit code |
| experiments/configs/ | Model and API configurations that refer to environment variables |
| experiments/notebooks/ | Colab setup and legal provision indexing notebooks |
| experiments/tests/ | Local tests |

## Run the local tests

From the repository root, install the data and test dependencies and run pytest.

~~~sh
python -m pip install -r experiments/requirements-data.txt
python -m pytest -q experiments/tests
~~~

The repository tracks code and configuration. Case records, case-level audit outputs, generated indices, and API keys are managed locally. See the [experiment guide](experiments/README.md) for setup and Colab usage.

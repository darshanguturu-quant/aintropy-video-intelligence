# Task 5 — Retrieval Benchmark Builder

Multi-dataset retrieval benchmark generator with anti-leakage GroupKFold partitioning, hybrid RRF retrieval, predictive answer accuracy, and 3x3 transfer matrix evaluation.

## Directory Structure
- `src/`: Core implementation and CLI entrypoint.
- `tests/`: Automated unit and integration test suite.
- `specs/`: Engineering specifications (`PRD.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `RULES.md`).
- `docs/`: Technical writeups and task documentation.
- `run.yaml`: Evaluator configuration and non-interactive commands.
- `requirements.txt`: Environment dependencies.

## Execution & Verification Commands
```bash
# Setup dependencies
pip install -r requirements.txt

# Run Task Execution Commands
python src/main.py --help
python src/main.py build-benchmark --videomme test.jsonl --output artifacts/retrieval_benchmark.json
python src/main.py evaluate-benchmark --benchmark artifacts/retrieval_benchmark.json --output artifacts/retrieval_metrics.json

# Run Test Suite
pytest tests/ -v
```

## Grader Bot Integration (`run.yaml`)
This folder is fully compatible with the [AIntropy Grader Bot](https://github.com/apps/aintropy-grader-bot).

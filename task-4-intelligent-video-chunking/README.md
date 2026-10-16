# Task 4 — Intelligent Video Chunking

Content-aware video chunking engine evaluating visual scene cuts, speech pauses, and motion onsets in linear time with 5%-15% sliding overlap and hierarchical schemas.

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
python src/main.py benchmark-chunker

# Run Test Suite
pytest tests/ -v
```

## Grader Bot Integration (`run.yaml`)
This folder is fully compatible with the [AIntropy Grader Bot](https://github.com/apps/aintropy-grader-bot).

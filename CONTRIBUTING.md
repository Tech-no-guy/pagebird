# Contributing to `aibrowse`

Thank you for your interest in contributing!

## Local Setup

```bash
git clone https://github.com/Tech-no-guy/aibrowse.git
cd aibrowse
python -m venv .venv
.venv\Scripts\activate  # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## Checks Before Opening a PR

```bash
ruff check src tests
pytest
python -m build
```

All unit tests run offline with mocked Playwright pages and mocked LLM responses—no browser binary or API key is required for CI.

## Release Process

1. Update version in `pyproject.toml` and `src/aibrowse/__init__.py`.
2. Update `CHANGELOG.md`.
3. Push a matching tag (`git tag vX.Y.Z && git push origin vX.Y.Z`) to trigger automated PyPI Trusted Publishing.

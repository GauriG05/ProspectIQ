from pathlib import Path


def test_dockerfile_static_checks():
    dockerfile = Path("Dockerfile")
    assert dockerfile.exists()
    content = dockerfile.read_text(encoding="utf-8")

    assert "FROM python:3.12-slim" in content
    assert "requirements.txt" in content
    assert "playwright install --with-deps chromium" in content
    # Must never copy .env directly
    assert "COPY .env" not in content
    assert "CMD " in content


def test_dockerignore_excludes_secrets_and_outputs():
    content = Path(".dockerignore").read_text(encoding="utf-8")
    for entry in (".env", "venv", ".git", "logs", "output", "__pycache__"):
        assert entry in content


def test_github_actions_ci_workflow_checks():
    ci_path = Path(".github/workflows/ci.yml")
    assert ci_path.exists()
    content = ci_path.read_text(encoding="utf-8")

    assert "push:" in content
    assert "pull_request:" in content
    assert 'python-version: "3.12"' in content
    assert "pip install -r requirements.txt ruff" in content
    assert "playwright install --with-deps chromium" in content
    assert "compileall" in content
    assert "ruff check" in content
    assert "pytest -v" in content
    # Must not embed secrets or require live API keys for unit tests
    assert "gsk_" not in content
    assert "tvly-" not in content
    assert "GROQ_API_KEY:" not in content
    assert "TAVILY_API_KEY:" not in content

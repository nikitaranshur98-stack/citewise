import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import src.agent as agent
import src.config as config
import src.demo as demo
import src.history as history
import src.limits as limits
import src.verify as verify
from src.ingest import ingest_pdf
from src.schema import Briefing, Claim, Source
from src.verify import ClaimCheck, require_sources

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app.py")
MESSAGES = [
    SimpleNamespace(type="tool", name="document_search",
                    content="Source: my paper, v2.pdf, page 3\nPassage: text\nURL: https://fake.example"),
    SimpleNamespace(type="tool", name="web_search",
                    content="Title: A\nURL: https://real.example/a/\nSnippet: b"),
]


def source(kind, location):
    return Source(title="t", location=location, source_type=kind)


def briefing(*sources):
    claim = Claim(statement="![x](https://evil.example/p.png)", sources=list(sources), confidence="high")
    return Briefing(question="q", summary="s", claims=[claim], limitations="None")


@pytest.mark.parametrize("item, kept", [
    (source("web", "https://real.example/a"), True),
    (source("web", "http://real.example/a"), True),
    (source("web", "https://evil.example"), False),
    (source("web", "https://fake.example"), False),
    (source("web", "javascript:alert(1)"), False),
    (source("document", "my paper, v2.pdf, page 3"), True),
    (source("document", "my paper, v2.pdf, page 9"), False),
    (source("document", "other.pdf, page 3"), False),
])
def test_only_sources_from_tools_are_kept(item, kept):
    result = agent.drop_unknown_sources(briefing(item), MESSAGES)
    assert bool(result.claims[0].sources) is kept


def test_claim_without_sources_is_unsupported():
    checks = [ClaimCheck(claim_number=1, verdict="supported", reason="ok")]
    assert require_sources(briefing(), checks)[0].verdict == "unsupported"


@pytest.mark.parametrize("value, expected", [(None, True), ("", True), ("1", True), ("0", False)])
def test_demo_mode_is_the_default(monkeypatch, value, expected):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    if value is None:
        monkeypatch.delenv("DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("DEMO_MODE", value)
    try:
        assert importlib.reload(config).DEMO_MODE is expected
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_daily_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(limits, "DB_PATH", tmp_path / "usage.db")
    assert [limits.try_consume_question(2) for _ in range(3)] == [True, True, False]


def test_pdf_still_loads_and_uses_the_given_label():
    chunks = ingest_pdf(ROOT / "demo_docs" / "rag_paper.pdf", source_name="label.pdf")
    assert len(chunks) > 50
    assert {c.metadata["source"] for c in chunks} == {"label.pdf"}


@pytest.fixture
def app(monkeypatch, tmp_path):
    """The real app with the model, index and database files replaced."""
    monkeypatch.setattr(limits, "DB_PATH", tmp_path / "usage.db")
    monkeypatch.setattr(history, "DB_PATH", str(tmp_path / "chats.db"))
    monkeypatch.setattr(demo, "ensure_demo_index", lambda: 0)
    monkeypatch.setattr(agent, "build_agent", lambda structured=True: None)
    monkeypatch.setattr(agent, "run_research", lambda a, q: (
        briefing(source("web", "https://real.example/a")), [], ["web_search"]))
    monkeypatch.setattr(verify, "verify_briefing", lambda b, e: [
        ClaimCheck(claim_number=1, verdict="supported", reason="ok")])
    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(config, "MAX_QUESTIONS_PER_DAY", 1)
    return lambda: AppTest.from_file(APP, default_timeout=60).run()


def test_app_answers_and_does_not_render_model_markdown(app):
    page = app()
    assert not page.exception
    page.chat_input[0].set_value("hello").run()
    assert not page.exception
    text = " ".join(m.value for m in page.markdown)
    assert "evil.example" in text.replace("\\", "")
    assert "![x](" not in text


def test_refresh_does_not_reset_the_daily_limit(app):
    app().chat_input[0].set_value("first").run()
    page = app().chat_input[0].set_value("second").run()
    assert any("daily limit" in w.value for w in page.warning)


def test_errors_are_generic(app, monkeypatch):
    def fail(*_):
        raise RuntimeError("SECRET-DETAIL")

    monkeypatch.setattr(agent, "run_research", fail)
    page = app().chat_input[0].set_value("hello").run()
    assert page.error and "SECRET-DETAIL" not in page.error[0].value


def test_full_version_opens(app, monkeypatch):
    monkeypatch.setattr(config, "DEMO_MODE", False)
    page = app()
    assert not page.exception
    assert any(h.value == "Your documents" for h in page.sidebar.header)

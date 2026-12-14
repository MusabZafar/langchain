import ast
import asyncio
import re
import runpy
from collections import Counter
from types import SimpleNamespace

import nbformat
import pytest
import requests
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy.exc import OperationalError

from langchain_app import ROOT, streamlit_apps
from langchain_app.database import classroom, read_tool
from langchain_app.documents import PAPERS, SAMPLE, load_papers, read_pdf, upload_index
from langchain_app.graph import bounded_match
from langchain_app.web_text import load_text

notebooks = sorted(p for p in ROOT.glob("*/*.ipynb")) + sorted(ROOT.glob("llmChatbot/*/*.ipynb"))


def sources(file):
    return [
        cell.source for cell in nbformat.read(file, as_version=4).cells if cell.cell_type == "code"
    ]


@pytest.mark.parametrize("file", notebooks, ids=lambda p: p.name)
def test_notebook(file):
    notebook = nbformat.read(file, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, file.name, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            assert not cell.outputs, f"Clear notebook outputs in {file.name}"


def test_no_credentials_or_retired_models():
    files = (
        notebooks
        + list(ROOT.glob("*/*.py"))
        + list(ROOT.glob("llmChatbot/*/*.py"))
        + list((ROOT / "src/langchain_app").glob("*.py"))
    )
    for path in files:
        text = path.read_text("utf8")
        if re.search(r"(?:pcsk_|AstraCS:|sk-|gsk_|lsv2_|hf_|AIza)[\w-]{16,}", text):
            pytest.fail(f"Check {path.name} for a credential literal", pytrace=False)
        if path.name != "test_project.py":
            assert not re.search(
                r"llama3-8b-8192|gemini-2\.[05]-(?:flash|pro)|allam-2-7b", text, re.I
            )


def test_papers_and_sample(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pages = load_papers()
    assert Counter(p.metadata["source"] for p in pages) == {"Attention.pdf": 15, "LLM.pdf": 46}
    assert any(p.metadata["page"] == 46 and p.page_content for p in pages)
    assert "$60,000" in read_pdf(SAMPLE.name, SAMPLE.read_bytes())[0].page_content
    with pytest.raises(ValueError):
        load_papers(tmp_path)


def test_session_and_upload_isolation():
    state, other = {}, {}
    first = SimpleNamespace(name="example.pdf", getvalue=SAMPLE.read_bytes)
    second = SimpleNamespace(name="example.pdf", getvalue=(PAPERS / "Attention.pdf").read_bytes)
    embed = lambda: DeterministicFakeEmbedding(size=8)
    a = upload_index(state, [first], embed)
    state["histories"]["old"] = "previous messages"
    assert upload_index(state, [first, first], embed) is a
    assert len(a.store) == 1
    b = upload_index(other, [second], embed)
    assert b is not a and all("Northbridge" not in p["text"] for p in b.store.values())
    assert upload_index(state, [second], embed) is not a
    assert not state["histories"]
    assert upload_index(state, [], embed) is None and "vectors" not in state


def test_chat_isolation(monkeypatch):
    calls = []

    def post(url, json, timeout):
        calls.append(json["messages"])
        assert timeout
        return SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"message": {"content": "answer"}}
        )

    monkeypatch.setattr(requests, "post", post)
    app = runpy.run_path(str(ROOT / "codingChatBot/app.py"))
    assert app["build_ui"]()
    chat = app["generate_response"]
    _, _, state = chat("A", [])
    chat("B", [])
    chat("follow up", state)
    assert [m["content"] for m in calls[1]] == ["B"]
    assert [m["content"] for m in calls[2]] == ["A", "answer", "follow up"]


def test_seed_and_database_scope(tmp_path):
    seed = runpy.run_path(str(ROOT / "Chat SQL/sqlite.py"))["seed"]
    path = tmp_path / "student.db"
    seed(path)
    seed(path)
    engine = classroom(path)
    reader, cols = read_tool(engine, "STUDENT")
    assert "MARKS" in cols
    assert len(reader.invoke({})) == 5
    assert reader.invoke({"operation": "max", "column": "MARKS"}) == [{"max": "100"}]
    assert len(reader.invoke({"filter_column": "SECTION", "value": "A"})) == 4
    with pytest.raises(ValueError):
        reader.invoke({"column": "unknown"})
    with engine.connect() as conn, pytest.raises(OperationalError):
        conn.exec_driver_sql("CREATE TABLE should_fail (id INTEGER)")


def test_graph_and_prompt():
    assert bounded_match("MATCH (m:Movie) RETURN m").endswith("LIMIT 25")
    with pytest.raises(ValueError):
        bounded_match("CREATE (m:Movie) RETURN m")
    ctx = {}
    for src in sources(ROOT / "GraphDB-Langchain/promptstatergies.ipynb"):
        if "examples = [" in src or "FewShotPromptTemplate" in src:
            exec(src, ctx)
    rendered = ctx["prompt"].format(question="test", schema="MovieSchema")
    assert "MovieSchema" in rendered and "Casino" in rendered


def test_supervisor_does_not_replace_question():
    from langchain_core.messages import AIMessage, HumanMessage

    ctx = dict(
        AIMessage=AIMessage,
        HumanMessage=HumanMessage,
        Dict=dict,
        SupervisorState=dict,
        create_supervisor_chain=lambda: SimpleNamespace(
            invoke=lambda state: AIMessage(content="DONE")
        ),
    )
    src = next(
        s for s in sources(ROOT / "MCPlangchain/multiAIagent.ipynb") if "def supervisor_agent(" in s
    )
    exec(src, ctx)
    state = {"messages": [HumanMessage(content="topic"), AIMessage(content="update")]}
    for agent, field in [
        ("researcher", "research_data"),
        ("analyst", "analysis"),
        ("writer", "final_report"),
        ("end", None),
    ]:
        result = ctx["supervisor_agent"](state)
        assert result["current_task"] == "topic" and result["next_agent"] == agent
        if field:
            state[field] = "completed"


def test_restricted_urls():
    for url in ["http://docs.python.org", "https://example.com", "https://youtu.be/invalid"]:
        with pytest.raises(ValueError):
            load_text(url)


def test_translation_route(monkeypatch):
    from fastapi.testclient import TestClient

    ns = runpy.run_path(str(ROOT / "llmChatbot/langchain/serve.py"))

    async def translate(data):
        return "Bonjour"

    monkeypatch.setitem(
        ns["translate"].__globals__, "build_chain", lambda: SimpleNamespace(ainvoke=translate)
    )
    with TestClient(ns["app"]) as client:
        assert (
            client.post(
                "/chain/invoke", json={"input": {"language": "French", "text": "Hello"}}
            ).json()["output"]
            == "Bonjour"
        )
        assert client.post("/chain/invoke", json={}).status_code == 422


def test_mcp_math(tmp_path, monkeypatch):
    ns = runpy.run_path(str(ROOT / "MCPlangchain/client.py"))
    monkeypatch.chdir(tmp_path)

    async def calculate():
        tools = {tool.name: tool for tool in await ns["math_tools"]()}
        answer = await tools["multiply"].ainvoke({"a": 8, "b": 12})
        assert "96" in str(answer)

    asyncio.run(calculate())


@pytest.mark.parametrize(
    "script",
    streamlit_apps(),
    ids=lambda p: str(p.relative_to(ROOT)),
)
def test_app_startup(script, monkeypatch):
    from streamlit.testing.v1 import AppTest

    if script.parent.name == "mathgpt":
        monkeypatch.setenv("GROQ_API_KEY", "dummy-server-value")
    app = AppTest.from_file(str(script)).run(timeout=60)
    assert not app.exception
    if script.parent.name == "mathgpt":
        assert app.text_input[0].value == ""


def test_example_index(capsys):
    from langchain_app import main

    main()
    text = capsys.readouterr().out
    assert text.count("streamlit run") == 9
    assert "tests" not in text


def test_multi_agent_notebook(monkeypatch):
    import langchain.chat_models as models
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    def answer(prompt):
        return AIMessage(content="offline result")

    class Model(RunnableLambda):
        def bind_tools(self, tools):
            return self

    monkeypatch.setattr(models, "init_chat_model", lambda *args, **kwargs: Model(answer))
    ctx = {}
    for src in sources(ROOT / "MCPlangchain/multiAIagent.ipynb"):
        exec(src, ctx)
    assert "offline result" in ctx["response"]["final_report"]
    assert ctx["response"]["current_task"] == "What are the benefits and risks of AI in healthcare?"


def test_provider_constructors(monkeypatch):
    from langchain_community.tools import DuckDuckGoSearchRun
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_huggingface import HuggingFaceEndpoint

    from langchain_app import GEMINI_MODEL, HF_MODEL
    from langchain_app.router import router_model

    monkeypatch.setenv("AGENTROUTER_API_KEY", "dummy")
    assert router_model()
    assert ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key="dummy")
    assert DuckDuckGoSearchRun()
    endpoint = HuggingFaceEndpoint(
        repo_id=HF_MODEL,
        task="text-generation",
        huggingfacehub_api_token="dummy",
        max_new_tokens=450,
    )
    assert endpoint.client.token == "dummy"
    assert "token" not in endpoint.model_kwargs


def test_reader_rejects_privileged_role(monkeypatch):
    from langchain_neo4j import Neo4jGraph

    from langchain_app.graph import MovieReader

    monkeypatch.setattr(Neo4jGraph, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(Neo4jGraph, "query", lambda self, query: [{"roles": ["reader", "admin"]}])
    for key in ["NEO4J_URI", "NEO4J_READER_USERNAME", "NEO4J_READER_PASSWORD"]:
        monkeypatch.setenv(key, "dummy")
    with pytest.raises(ValueError, match="reader"):
        MovieReader()


def test_uploaded_pdf_chat(monkeypatch):
    import langchain_groq
    import langchain_huggingface
    import streamlit as st
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from streamlit.testing.v1 import AppTest

    file = SimpleNamespace(name=SAMPLE.name, getvalue=SAMPLE.read_bytes)
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: [file])
    monkeypatch.setattr(
        langchain_huggingface,
        "HuggingFaceEmbeddings",
        lambda **kwargs: DeterministicFakeEmbedding(size=8),
    )
    fake = FakeListChatModel(responses=["$60,000", "What is the total?", "$120,000"])
    monkeypatch.setattr(langchain_groq, "ChatGroq", lambda **kwargs: fake)
    app = AppTest.from_file(str(ROOT / "RAG Document Q&A/main.py"), default_timeout=45).run()
    app.text_input[0].set_value("dummy").run()
    app.chat_input[0].set_value("Evening staffing?").run()
    app.chat_input[0].set_value("And the total?").run()
    assert not app.exception and not app.error
    assert [msg.content for msg in app.session_state["histories"]["default"]] == [
        "Evening staffing?",
        "$60,000",
        "And the total?",
        "$120,000",
    ]
    assert len(app.session_state["vectors"].store) == 1
    app.button[0].click().run()
    assert not app.session_state["histories"]["default"]


def test_debug_graph():
    from langgraph_cli.config import validate_config_file

    cfg = validate_config_file(ROOT / "Debuging/langgraph.json")
    assert "tool_agent" in cfg["graphs"]
    assert runpy.run_path(str(ROOT / "Debuging/agent.py"))["tool_agent"]

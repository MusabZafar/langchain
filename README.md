# Learning LangChain through small projects

This repository brings together small Python projects for exploring LangChain and LangGraph. You can chat with a local model, ask questions about a PDF, query a classroom database, or build an agent that uses tools. Each example runs on its own, so you can pick the one that interests you and start there.

If you're new here, try the Q&A chatbot first. Then explore the PDF and SQL demos using the included fictional library budget and classroom data. The notebooks go further into conversation memory, retrieval, graph workflows and multi-agent systems.

The examples use Python 3.13. Some run with local models through Ollama, while others need an API key for a hosted provider.

## Set up the environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these PowerShell commands from the repository root.

```powershell
$env:PYTHONUTF8 = '1'
uv sync --locked
uv pip check
uv run langchain
uv run python -m pytest -q
```

Run `uv run langchain` whenever you need a reminder of how to launch the examples. If you're working in a notebook, select the project's `.venv` as your kernel.

The root `pyproject.toml` and `uv.lock` define the tested environment. Requirements files are also included for pip users, and the coding assistant has its own setup. The automated tests use fake credentials and local services, so you can run them before connecting a provider account.

When you're ready to connect a provider, copy the example environment file with the command below. It keeps an existing `.env` in place. Open that file and fill in the variables needed by the demo you want to run.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

These are learning projects intended to run on your own machine. Keep the apps on loopback, since anyone using a shared UI could make requests billed to your API key. Use sample data while experimenting, keep secrets out of notebooks and clear notebook outputs before committing. If a key has already been committed, revoke it in the provider console. Editing the file alone leaves the old key in Git history.

### Where your data goes

Hosted models receive the context you submit, including any document passages a demo retrieves. Search tools send queries to their search services. Local models may need an initial download, and remote APIs or hosted databases may charge for usage.

LangSmith tracing is off by default. If you enable it with `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`, traces may include model inputs, outputs and tool data.

## Run a demo

Choose a Streamlit app from the table and replace `path/to/app.py` in the command below with its path. Keep the quotes around paths that contain spaces.

```powershell
uv run streamlit run "path/to/app.py"
```

For example, `uv run streamlit run "Q & A chatbot/app.py"` opens the Gemini chatbot. Run one app at a time, or give each app a different Streamlit port. The table includes a first question or check to help you see whether each demo is working.

| Path | Setup and first check |
|---|---|
| `Q & A chatbot/app.py` | Supply a Google key in the sidebar or `GOOGLE_API_KEY`. Select a Gemini model, ask a question and click **Ask**. |
| `Q & A chatbot/ollama_chat.py` | Run Ollama locally and pull a model such as `ollama pull llama3.2`. Select the same name in the UI. |
| `mathgpt/app.py` | Supply a Groq key in the sidebar or `GROQ_API_KEY`. Try the fruit question. The expected total is 69. The Wikipedia tool makes external requests. |
| `Chat SQL/app.py` | Provide a Groq key. Ask for the highest mark in the bundled SQLite table. The expected answer is 100. MySQL requirements are below. |
| `Text Summarization Langchain/app.py` | Provide a Groq key. Leave the uploader empty to summarize the fictional library budget. Check for the $120,000 total. Uploaded text goes to Groq. |
| `HuggingFaceWithLangchain/app.py` | Supply a Hugging Face inference token and a supported HTTPS page or public YouTube video with an English transcript. The first 12,000 characters go to the configured endpoint. Use a provider that supports text generation for `HF_MODEL`. |
| `RAG Document Q&A/main.py` | Enter a Groq key and upload `output/pdf/budget_speech.pdf`. Ask how much went to evening staffing. Expect $60,000. Embeddings run locally. Replacing the upload set resets its index and conversations. Retrieved passages go to Groq. |
| `RAG Document Q&A/app.py` | Run Ollama with `ollama pull nomic-embed-text`. Set `AGENTROUTER_API_KEY` and a compatible `AGENTROUTER_MODEL`. Click **Index all papers**. The two samples provide 61 text pages. Questions and matching passages go to the third-party AgentRouter endpoint. |
| `RAG Document Q&A/search_Engine_tool_agent.py` | Supply a Groq key and ask for recent research. Tools query DuckDuckGo, Wikipedia and arXiv. |

### Other entry points

- **Coding assistant** — Run `ollama create ProCoder -f codingChatBot/modelfile`, then `uv run python codingChatBot/app.py`. Gradio keeps up to ten complete turns per browser session. Ollama must listen on localhost port 11434.
- **Translation API** — Set `GROQ_API_KEY` and run `uv run python llmChatbot/langchain/serve.py`. Open [the API docs](http://127.0.0.1:8000/docs) or send the request below. The translation runs through LangServe.
- **MCP** — Set `GROQ_API_KEY` and run `uv run python MCPlangchain/main.py`. It starts the math child process and asks for (3 + 5) × 12. Expect 96. To add fictional weather, start `uv run python MCPlangchain/weather.py` in another terminal first. The weather endpoint uses port 8001.
- **AgentRouter CLI** — Run `uv run python "RAG Document Q&A/router_chat.py"` with the router variables above. Enter `exit` to finish.
- **LangGraph** — Set `GROQ_API_KEY` and run `uv run langgraph dev --config Debuging/langgraph.json --no-browser` with the local environment configured. The exported graph is `tool_agent`.

```powershell
$body = @{ input = @{ language = 'French'; text = 'Hello' } } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chain/invoke -ContentType application/json -Body $body
```

## Working with the database examples

Start with the included SQLite classroom data if you want to try database Q&A. The MySQL and Neo4j examples need a little more setup. Their account permissions are part of how the examples limit database access, so follow the requirements below before connecting them.

- **SQLite** opens the included file in read-only mode. Run `uv run python "Chat SQL/sqlite.py"` to seed missing example rows. Repeating it preserves existing grades.
- **MySQL** requires an isolated account with direct SELECT grants limited to one approved table or view. The app rejects roles and extra privileges, sets a read-only session with a query timeout and accepts only simple table names. The model chooses a row lookup or aggregate, an optional filter and ordering. SQLAlchemy constructs the query from reflected columns and bound values. The model can see the table name, column names and up to 25 returned rows. Do not expose this form to untrusted users.
- **Neo4j** requires a dedicated movie database with role support and the schema procedures used by the Neo4j integration. Set `NEO4J_URI` and the two `NEO4J_READER_*` variables. The QA account must have only the built-in reader and public roles. To seed movies once, use separate writer credentials, set `import_movies = True` in the setup cell and run it. Return it to false, remove the writer credentials and restart the kernel before ordinary use. The importer downloads the sample movie CSV. Generated reads are restricted to MATCH queries with a timeout and 25-result cap. The role enforces read-only access. Groq receives the schema and results.

## Notebook guide

Pick a topic below and run its notebook from the first cell in a fresh kernel. Model settings are read when `langchain_app` loads, so restart the kernel after changing them. For hosted examples, check that your account has access to the selected model before running the whole notebook.

| Folder | Topics and services |
|---|---|
| `basicChatBot`, `Debuging` | Groq, graph routing, memory and human assistance. Set `TAVILY_API_KEY` for search examples. |
| `langchain-agents-and-tools` | Messages, tool calls, structured output and middleware. Uses Groq or Gemini. Email and weather tools are simulations. |
| `llmChatbot` | Translation chains, message history and Chroma vector search. Groq and local embeddings. |
| `MCPlangchain` | Supervisor and worker workflows. Groq with optional Tavily web research. |
| `GraphDB-Langchain` | Neo4j ingestion, Cypher Q&A and schema-aware few-shot prompts. See the role requirements above. |
| `HuggingFaceWithLangchain` | Hugging Face inference and embeddings. Set `HF_TOKEN` for hosted inference. |
| `Hybrid Search RAG pincone and langanchain` | Local BM25 and dense vectors. `PINECONE_API_KEY` allows creation of a 384-dimensional index and upserts into the demo namespace. |
| `PDFQuery_Langchain` | The sample PDF is embedded through OpenAI and stored in Astra DB. Set `OPENAI_API_KEY`, `ASTRA_DB_API_ENDPOINT` and `ASTRA_DB_APPLICATION_TOKEN`. Use a disposable database. |
| `RAG Document Q&A` | Search tools, web loaders, FAISS, Hugging Face embeddings and Groq. |
| `Text Summarization Langchain` | Speech and PDF summarization with Groq. The separate PyTorch notebook demonstrates a small untrained transformer. |

## Checks before sharing

If you've changed an example and want to share it, run these checks from the repository root.

```powershell
uv lock --check
uv pip check
uv run python -m pytest -q
```

The tests cover notebook structure, app startup, data isolation, read-only database access, a mocked LangServe request and local MCP math. You'll still need to try the relevant live integration to check hosted inference, account access, retrieval quality, live database privileges and model availability.

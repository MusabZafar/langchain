"""Local translation API. The provider client is created only on a request."""

from fastapi import FastAPI, HTTPException
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq
from langserve import add_routes
from pydantic import BaseModel, Field

from langchain_app import GROQ_MODEL, required

app = FastAPI(title="LangChain translation service")


class Translation(BaseModel):
    language: str = Field(min_length=1, max_length=60)
    text: str = Field(min_length=1, max_length=12000)


def build_chain():
    prompt = ChatPromptTemplate.from_messages(
        [("system", "Translate the following into {language}."), ("user", "{text}")]
    )
    return (
        prompt
        | ChatGroq(model=GROQ_MODEL, api_key=required("GROQ_API_KEY"), temperature=0)
        | StrOutputParser()
    )


async def translate(data) -> str:
    try:
        payload = data if isinstance(data, dict) else data.model_dump()
        return await build_chain().ainvoke(payload)
    except Exception as exc:
        raise HTTPException(503, "Translation unavailable. Check Groq configuration.") from exc


add_routes(
    app,
    RunnableLambda(translate),
    path="/chain",
    input_type=Translation,
    output_type=str,
    config_keys=(),
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)

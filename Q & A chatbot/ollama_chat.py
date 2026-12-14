import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM

from langchain_app import configure

configure()

## Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries."),
        ("user", "Question: {question}"),
    ]
)


def generate_response(question: str, model_name: str, temperature: float) -> str:
    llm = OllamaLLM(model=model_name, temperature=temperature)
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    return chain.invoke({"question": question})


## Title of the app
st.title("Simple Q&A Chatbot With OLLAMA")

## Sidebar for settings
st.sidebar.title("Settings")
selected_model = st.sidebar.selectbox(
    "Select an Ollama model",
    ["llama3.2", "mistral", "gemma2"],
)
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7)

## Main interface for user input
st.write("Go ahead and ask any question")
user_input = st.text_input("You:")

if st.button("Ask") and user_input.strip():
    try:
        with st.spinner("Generating response..."):
            response = generate_response(user_input, selected_model, temperature)
        st.write(response)
    except Exception:
        st.error("Make sure Ollama is running and the model is pulled.")
else:
    st.info("Please provide a query.")

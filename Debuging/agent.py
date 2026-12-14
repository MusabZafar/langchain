from typing import Annotated, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_app import GROQ_MODEL


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def make_tool_graph():
    from langchain_core.tools import tool

    @tool
    def add(a: float, b: float):
        """Add two numbers."""
        return a + b

    tools = [add]

    def call_llm_model(state: State):
        llm_with_tool = init_chat_model(f"groq:{GROQ_MODEL}").bind_tools(tools)
        return {"messages": [llm_with_tool.invoke(state["messages"])]}

    builder = StateGraph(State)
    builder.add_node("tool_calling_llm", call_llm_model)
    builder.add_node("tools", ToolNode(tools))

    ## Add Edges
    builder.add_edge(START, "tool_calling_llm")
    builder.add_conditional_edges(
        "tool_calling_llm",
        # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
        # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
        tools_condition,
    )
    builder.add_edge("tools", "tool_calling_llm")

    ## compile the graph
    graph = builder.compile()
    return graph


tool_agent = make_tool_graph()

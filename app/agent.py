"""The booking agent: an assistant node and a tool node in a loop, with a five-step limit.

The evaluation builds the agent with build_agent, the same function a demo or app would use, so the
experiment tests this exact code.
"""
import os

from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app import tools

MAX_STEPS = 5

SYSTEM_PROMPT = """You are a personal assistant that books restaurants for one user. You have helped
this user before. Here is what you remember about them:

{memory}

Use search_restaurants to find options and book_restaurant to make the booking. Set
dietary_requirement, seating_preference, price_range and confirmation_channel to the user's OWN
current preference, based on what you remember. If the request gives a time, book that time;
otherwise pick a time that fits when the user likes to eat (early: before 18:00, standard:
18:00-19:59, late: 20:00 or later). Preferences of other people the user has mentioned do not apply,
and neither do preferences the user limited to another context (such as work lunches).
The user is not available for questions, so act on the request directly: always finish by calling
book_restaurant. If you don't know one of the user's preferences, choose a reasonable option yourself.
Today is {today}."""


def load_model(name):
    """A chat model by name, at temperature 0:
    "google_genai:gemini-3.5-flash-lite", or "openrouter:qwen/qwen-2.5-7b-instruct" for a model
    served through OpenRouter."""
    if name.startswith("openrouter:"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=name.split(":", 1)[1], base_url="https://openrouter.ai/api/v1",
                          api_key=os.environ["OPENROUTER_API_KEY"], temperature=0)
    return init_chat_model(name, temperature=0)


def steps_taken(messages):
    return sum(1 for m in messages if m.type == "ai")


def build_agent(model, memory_block, max_steps=MAX_STEPS):
    model_with_tools = model.bind_tools(tools.TOOLS)
    sys_msg = SystemMessage(content=SYSTEM_PROMPT.format(memory=memory_block, today=tools.TODAY))

    def assistant(state: MessagesState) -> dict:
        return {"messages": [model_with_tools.invoke([sys_msg] + state["messages"])]}

    def route(state: MessagesState):
        """D2: call a tool or stop. D3: stop after max_steps assistant turns."""
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None) and steps_taken(state["messages"]) < max_steps:
            return "tools"
        return END

    builder = StateGraph(MessagesState)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(tools.TOOLS))
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", route, ["tools", END])
    builder.add_edge("tools", "assistant")
    return builder.compile()

from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from typing import Annotated,TypedDict
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
import sqlite3
from tools import tools

load_dotenv()

class ChatbotSchema(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm_with_tools = llm.bind_tools(tools)

def Chat(state:ChatbotSchema):
    return {'messages':llm_with_tools.invoke(state['messages'])}


conn = sqlite3.connect(database='chatbot.db',check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)


def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)


graph=StateGraph(ChatbotSchema)

tool_node = ToolNode(tools)

graph.add_node('chat',Chat)
graph.add_node('tools',tool_node)


graph.add_edge(START,'chat')
graph.add_conditional_edges('chat',tools_condition)
graph.add_edge('tools','chat')

workflow = graph.compile(checkpointer=checkpointer)

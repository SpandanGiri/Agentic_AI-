from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from typing import Annotated
from langgraph.graph.message import add_messages

load_dotenv()

class ChatbotSchema:
    messages:Annotated[list[BaseMessage],add_messages]

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

def Chat(state:ChatbotSchema):

    state['messages']=[llm.invoke(state['messages'])]

    return state

graph=StateGraph(ChatbotSchema)

graph.add_node('chat',Chat)

graph.add_edge(START,'chat')
graph.add_edge('chat',END)

workflow = graph.compile()


while True:
    query = input("Ask me anything ...\n")
    
    if query.strip().lower() in ['exit','bye','quit']:
       break
    
    initial_state = {'messages':HumanMessage(content=query)}

    response = workflow.invoke(initial_state)['messages'][-1].text

    print(response)

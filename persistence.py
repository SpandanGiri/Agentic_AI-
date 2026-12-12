from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from typing import Annotated,TypedDict
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

class JokeState(TypedDict):
    topic:str
    joke: str
    explanation: str


def generate_joke(state:JokeState):
    prompt = f'generate a joke on the topic {state["topic"]}'
    response = llm.invoke(prompt).text

    return {'joke': response}

def generate_explanation(state:JokeState):
    prompt = f'write an explanation for the joke - {state["joke"]}'
    response = llm.invoke(prompt).text

    return {'explanation': response}


checkpointer=InMemorySaver()

graph=StateGraph(JokeState)


graph.add_node('generate_joke',generate_joke)
graph.add_node('generate_explanation',generate_explanation)


graph.add_edge(START,'generate_joke')
graph.add_edge('generate_joke','generate_explanation')
graph.add_edge('generate_explanation',END)

workflow = graph.compile(checkpointer=checkpointer)

initial_state={
    'topic':'pizza'
}

config1={'configurable':{'thread_id':'1'}}

response = workflow.invoke(initial_state,config=config1)

#print(response)

states = list(workflow.get_state_history(config=config1))

print(states)
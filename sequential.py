from langgraph.graph import StateGraph , START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

class LlmState(TypedDict):
    question:str
    answer:str

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

def llm_query (state:LlmState) -> LlmState:


    question = state['question']
    prompt = f"Answer the following question {question}"

    state['answer'] = llm.invoke(prompt).content

    return state



graph = StateGraph(LlmState)

graph.add_node('llm_query',llm_query)
graph.add_edge(START,'llm_query')
graph.add_edge('llm_query',END)

workflow = graph.compile()

initial_state = {'question':'How far is earth from Sun ? '}

final_state = workflow.invoke(initial_state)

print(final_state['answer'].text)
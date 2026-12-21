from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from typing import Annotated,TypedDict,Dict,Any,Optional
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.vectorstores import FAISS
import sqlite3
from tools import tools
import tempfile,os

load_dotenv()

_THREAD_RETRIEVERS : Dict[str,Any] = {}
_THREAD_METADATA : Dict[str,Any] = {}

def _get_thread_retriever(thread_id):
    if thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]
    return None

def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name


    docs = PyPDFLoader(temp_path).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
    )    
    chunks = splitter.split_documents(docs)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",  
    )

    vector_store = FAISS.from_documents(chunks, embeddings)
    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )

    _THREAD_RETRIEVERS[str(thread_id)] = retriever
    _THREAD_METADATA[str(thread_id)] = {
        "filename": filename or os.path.basename(temp_path),
        "documents": len(docs),
        "chunks": len(chunks),
    }

    os.remove(temp_path)
    return {
        "filename": filename or os.path.basename(temp_path),
        "documents": len(docs),
        "chunks": len(chunks),
    }

    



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

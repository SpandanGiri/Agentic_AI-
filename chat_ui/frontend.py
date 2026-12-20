import streamlit as st
from langchain_core.messages import BaseMessage, HumanMessage
from backend import workflow,retrieve_all_threads
import uuid

def generate_new_chat():
    st.session_state['message_history']=[]
    st.session_state['thread_id']=uuid.uuid4()
    st.session_state['thread_list'].append(st.session_state['thread_id'])

def load_conversation(thread_id):
    state = workflow.get_state(config={"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", [])

    return messages

st.sidebar.title('Chat')

if  st.sidebar.button('New Chat'):
    generate_new_chat()

st.sidebar.header('My Conversation')



if 'message_history' not in st.session_state:
    st.session_state['message_history']=[]

if 'thread_list' not in st.session_state:
    thread_list = retrieve_all_threads()
    st.session_state['thread_list']=thread_list

if 'thread_id' not in st.session_state:
    st.session_state['thread_id']=uuid.uuid4()
    st.session_state['thread_list'].append(st.session_state['thread_id'])

config={'configurable':{'thread_id': st.session_state['thread_id']}}


    
for thread in st.session_state['thread_list']:

    if st.sidebar.button(str(thread)):
        st.session_state['thread_id']=thread
        messages = load_conversation(thread)

        temp_messages=[]
        for msg in messages:

            if isinstance(msg, HumanMessage):
                role = 'user'
            else:
                role = 'assistant'

            temp_messages.append({'role': role, 'content': msg.text})

        st.session_state['message_history'] = temp_messages


for message in st.session_state['message_history']:

    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:

    with st.chat_message('user'):
        st.text(user_input)
        message={'role':'user','content':user_input}
        st.session_state['message_history'].append(message)


    with st.chat_message('assistant'):

        initial_state = {'messages':HumanMessage(content=user_input)}
        ai_response = workflow.invoke(initial_state,config=config)['messages'][-1].text

        st.text(ai_response)
        message={'role':'assistant','content':ai_response}
        st.session_state['message_history'].append(message)
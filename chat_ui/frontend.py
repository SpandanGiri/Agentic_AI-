import streamlit as st
from langchain_core.messages import BaseMessage, HumanMessage
from backend import workflow


config={'configurable':{'thread_id':'1'}}

if 'message_history' not in st.session_state:
    st.session_state['message_history']=[]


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
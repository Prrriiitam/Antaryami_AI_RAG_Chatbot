import streamlit as st 
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

import os
API_KEY = os.getenv("API_KEY")

st.header("Antaryami")

with st.sidebar: 
    st.title("Your Documet")
    file = st.file_uploader("Upload your file in pdf format and start asking questions", type="pdf")


# Now extract the text
if file is not None: 
    with pdfplumber.open(file) as pdf: 
        text = ""
        for page in pdf.pages: 
            text += page.extract_text()+ "\n"
    # st.write(text)

    # Now chunk the extracted text

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size = 1000,
        chunk_overlap = 200
    )
    chunks = text_splitter.split_text(text)
    #st.write(chunks)

    # Convert the chunk into embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Store the embeddings to vector DB
    vector_store = FAISS.from_texts(chunks,embeddings)


    #get user question
    user_question = st.text_input("Type your question")


    # give answer

    # chain = question -> embedding -> similarity search -> result to LLM -> response

    retriver = vector_store.as_retriever(
        search_type = "mmr", # mmr similar search Tecbnique
        search_kwargs = {"k":4} # take 4th closest match
    )

    def format_docs(docs): 
        return "\n\n".join([doc.page_content for doc in docs])
    
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0.3,
        api_key=API_KEY
    )

    #provide the prompts
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a PDF document.\n\n"
         "Guidelines:\n"
         "1. Provide complete, well-explained answers using the context below.\n"
         "2. Include relevant details, numbers, and explanations to give a thorough response.\n"
         "3. If the context mentions related information, include it to give fuller picture.\n"
         "4. Only use information from the provided context - do not use outside knowledge.\n"
         "5. Summarize long information, ideally in bullets where needed\n"
         "6. If the information is not in the context, say so politely.\n\n"
         "Context:\n{context}"),
        ("human", "{question}")
    ])


    chain = (
        {"context": retriver | format_docs, "question": RunnablePassthrough()}
        | prompt 
        | llm 
        | StrOutputParser()
    )

    if user_question: 
        response = chain.invoke(user_question)
        st.write(response)
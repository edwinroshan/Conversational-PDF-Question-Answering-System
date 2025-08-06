import streamlit as st
from langchain.agents import initialize_agent, Tool
from langchain.agents.agent_types import AgentType
from langchain.chains.conversation.memory import ConversationBufferMemory
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.question_answering import load_qa_chain
import os
import tempfile
import warnings

warnings.filterwarnings("ignore")

# Your Google API Key (use secure storage in production)
GOOGLE_API_KEY = "AIzaSyBoY0Dj8NFeHHSm_sXpzsN-CyhPtnSduw4"

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY
)

# Streamlit session state setup
if "agent" not in st.session_state:
    st.session_state.agent = None
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "pdf_uploaded" not in st.session_state:
    st.session_state.pdf_uploaded = False

# PDF Processing
def extract_text_from_pdf(pdf_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(pdf_file.read())
        tmp_file_path = tmp_file.name
    loader = PyPDFLoader(tmp_file_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)
    return docs

# Vector store creation
def create_vectorstore(docs):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=GOOGLE_API_KEY
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore

# Calculator tool
def calculator_tool(expression: str) -> str:
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"Error in calculation: {e}"

# PDF QA Tool
def create_pdf_tool():
    def ask_question_from_pdf(query: str) -> str:
        if not st.session_state.pdf_uploaded or st.session_state.vectorstore is None:
            return "No PDF uploaded yet."
        try:
            docs = st.session_state.vectorstore.similarity_search(query)
            chain = load_qa_chain(llm=llm, chain_type="stuff")
            result = chain.invoke({"input_documents": docs, "question": query})
            return result.get("output_text", "No answer found.")
        except Exception as e:
            return f" PDF Tool Error: {str(e)}"
    
    return Tool(
        name="PDF_QA",
        func=ask_question_from_pdf,
        description="Use this tool to answer questions from the uploaded PDF."
    )

# Streamlit Interface
def main():
    
    st.title("Chat about the uploading pdf")

    pdf_file = st.file_uploader("Upload your PDF", type="pdf")

    if pdf_file is not None and not st.session_state.pdf_uploaded:
        with st.spinner("Processing PDF..."):
            try:
                docs = extract_text_from_pdf(pdf_file)
                st.session_state.vectorstore = create_vectorstore(docs)
                st.session_state.pdf_uploaded = True
                st.success("PDF uploaded and processed!")
            except Exception as e:
                st.error(f"Error while processing PDF: {e}")
                return

    # Define tools
    tools = [
        create_pdf_tool(),
        Tool(
            name="Calculator",
            func=calculator_tool,
            description="Evaluates simple math expressions like '2 + 2 * 3'"
        )
    ]

    # Set up memory + agent
    memory = ConversationBufferMemory(memory_key="chat_history")
    if st.session_state.agent is None:
        st.session_state.agent = initialize_agent(
            tools=tools,
            llm=llm,
            agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
            verbose=True,
            memory=memory
        )

    # User Input
    user_input = st.text_input("💬 Ask a question:")

    if user_input and st.session_state.agent:
        with st.spinner("Thinking..."):
            try:
                response = st.session_state.agent.invoke({"input": user_input})
                st.write("**AI Response:**", response["output"])
            except Exception as e:
                st.error(f"Agent Error: {str(e)}")

if __name__ == "__main__":
    main()




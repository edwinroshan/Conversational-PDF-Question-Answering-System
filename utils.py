from PyPDF2 import PdfReader
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.agents import tool

GOOGLE_API_KEY = 'AIzaSyBoY0Dj8NFeHHSm_sXpzsN-CyhPtnSduw4'

# Extract text from uploaded PDF
def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content
    return text

# Create vectorstore from text
def create_vectorstore(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    documents = text_splitter.create_documents([text])
    embedding = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
    return FAISS.from_documents(documents, embedding)

# External calculator tool
@tool
def calculator_tool(expression: str) -> str:
    """Evaluate a math expression. Example: '2 + 3 * 5'"""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Calculation error: {str(e)}"

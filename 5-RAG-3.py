from langsmith import traceable
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEndpointEmbeddings

load_dotenv()

@traceable(name="Load PDF")
def load_pdf():
    loader = PyPDFLoader("./PDF_File.pdf")
    return loader.load()

@traceable(name="Split Documents")
def split_documents(docs, chunk_size=1000, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)

@traceable(name="Create Vector Store")
def build_vectorstore(splits):
    embedding_model = HuggingFaceEndpointEmbeddings(
        model="BAAI/bge-large-en-v1.5",
    )
    vectorstore = Chroma.from_documents(
        splits,
        embedding_model,
        collection_name="pdf_rag_collection",
        persist_directory="./chroma_db"
    )
    return vectorstore

@traceable(name="Setup Pipeline")
def setup_pipeline():
    docs = load_pdf()
    splits = split_documents(docs)
    vectorstore = build_vectorstore(splits)
    return vectorstore


model = ChatGroq(
    model="openai/gpt-oss-120b",
    max_tokens=4096,
    temperature=0.7,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

@traceable(name="PDF RAG (Full)")
def setup_pipeline_and_query(question: str):
    vector_store = setup_pipeline()

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    retriever_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })

    rag_chain = retriever_chain | prompt | model | StrOutputParser()

    config = {
        "run_name": "PDF RAG (FIX)"
    }
    return rag_chain.invoke(question, config=config)

if __name__ == "__main__":
    print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
    q = input("\nQ: ").strip()
    ans = setup_pipeline_and_query(q)
    print("\nA:", ans)

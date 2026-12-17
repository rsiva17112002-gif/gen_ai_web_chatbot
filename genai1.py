
import os

os.environ.setdefault("USER_AGENT", "my-rag-app")

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# STEP 1: Load Website


print("Loading website...", flush=True)

url = "https://docs.langchain.com/langsmith/python/managed-agents-agent-definition"

loader = WebBaseLoader(url)
docs = loader.load()

print("Website loaded:", len(docs), "documents", flush=True)


# STEP 2: Split Documents


splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

chunks = splitter.split_documents(docs)

print("Chunks created:", len(chunks), flush=True)


# STEP 3: Create Embeddings


print("Generating embeddings...", flush=True)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# =================================
# STEP 4: Store in Vector Database
# =================================

print("Storing documents...", flush=True)

vectorstore = InMemoryVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

print("Documents stored successfully!", flush=True)


# =================================
# STEP 5: Initialize LLM
# =================================

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# =================================
# STEP 6: Create Prompt
# =================================

prompt = ChatPromptTemplate.from_template("""
Answer the question using the provided context.

If the answer is not available in the context,
say "I don't know."

Context:
{context}

Question:
{question}

Answer:
""")


# =================================
# STEP 7: Format Retrieved Documents
# =================================

def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


# =================================
# STEP 8: Create RAG Chain
# =================================

rag_chain = (
    {
        "context": (lambda x: x["question"]) | retriever | format_docs,
        "question": lambda x: x["question"]
    }
    | prompt
    | llm
    | StrOutputParser()
)

print("\nRAG Chatbot is ready!", flush=True)


# =================================
# STEP 9: Ask Questions
# =================================

while True:

    question = input("\nAsk a question (or type exit): ")

    if question.lower() == "exit":
        print("Chatbot stopped.")
        break

    answer = rag_chain.invoke({
        "question": question
    })

    print("\nAI Answer:")
    print(answer)

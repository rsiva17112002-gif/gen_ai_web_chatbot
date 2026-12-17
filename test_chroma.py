import traceback
print("start")
try:
    from langchain_chroma import Chroma
    from langchain_ollama import OllamaEmbeddings
    from langchain_core.documents import Document

    emb = OllamaEmbeddings(model="nomic-embed-text")
    docs = [Document(page_content="The Deep Agents harness runs agents."),
            Document(page_content="Chroma stores vectors.")]
    print("building chroma...")
    db = Chroma.from_documents(docs, emb)
    print("count:", db._collection.count())
    print("done")
except Exception:
    traceback.print_exc()
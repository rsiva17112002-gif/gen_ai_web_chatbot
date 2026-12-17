from langchain_ollama import OllamaEmbeddings
e = OllamaEmbeddings(model="nomic-embed-text")
v = e.embed_query("hello")
print(len(v), v[:5])
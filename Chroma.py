from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings


loader=TextLoader("notes.txt")
file=loader.load()
print(file)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
splitted_docs=text_splitter.split_documents(file)

embeddings=OllamaEmbeddings(model="llama2")
vectordb=Chroma.from_documents(splitted_docs, embeddings)

print(vectordb)


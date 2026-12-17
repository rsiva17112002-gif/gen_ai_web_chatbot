from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader


# Loading  Normal text file
loader = TextLoader("AI.txt")
text_document = loader.load()
print(text_document)
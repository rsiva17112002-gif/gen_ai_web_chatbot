from langchain_community.document_loaders import PyPDFLoader

loader= PyPDFLoader("ai.pdf")
document=loader.load()
print(document)
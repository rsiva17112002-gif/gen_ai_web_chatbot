from langchain_text_splitters import RecursiveCharacterTextSplitter
text=""
with open("AI.txt", "r") as file:
    text = file.read()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    file=text_splitter.create_documents([text])
    print(file)
      
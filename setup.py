
from langchain_ollama import ChatOllama
import os
from langchain_core.prompts import ChatPromptTemplate

from dotenv import load_dotenv
load_dotenv()
# os.environ["LANGCHAIN_TRACING_V2"]="true"



llm = ChatOllama(
    model="llama3.2",
    temperature=0,
    num_predict=100
)


prompt = "Who are you?"



response = llm.invoke(prompt)

print("\nAI Response:")
print(response.content)


prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a pro at AI and can answer any questions related to it."),
    ("user", "{input}")
])

chain=prompt_template|llm

response=chain.invoke({"input": "What is langsmith?"})
print(response)
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-120b",
    max_tokens=4096,
    temperature=0.7,
)

prompt = PromptTemplate(
    input_variables=["query"],
    template="Give the best advice for tech on user query {query}"
)

chain = prompt | model | StrOutputParser()

response = chain.invoke({"query": "How to learn Python?"})

print(response)
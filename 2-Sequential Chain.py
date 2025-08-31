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

prompt1 = PromptTemplate(
    input_variables=["query"],
    template="Give the best advice for tech on {query}"
)

prompt2 = PromptTemplate(
    input_variables=["advice"],
    template="Summarize the following advice in one sentence: {advice}"
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser 

config = {
    'run_name': 'LangSmith Practice - Sequential Chain',
    'tags': [
        'langSmith Practice',
        'Groq',
        'OpenAI OSS'
    ],
    'metadata': {
        'model': 'openai/gpt-oss-120b',
        'max_tokens': 4096,
        'temperature': 0.7
    }
}

response = chain.invoke({"query": "How to learn Python?"}, config=config)

print(response)
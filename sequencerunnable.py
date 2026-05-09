from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

print(os.getenv("MISTRAL_API_KEY"))


# 1. Prompt Template -- Runnable
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple words"
)

# 2. Model -- Runnable
model = ChatMistralAI(model="mistral-small-2506")

# 3. Output Parser -- Runnable
parser = StrOutputParser()


chain = prompt | model | parser  # this chain also become runnable itself......

result = chain.invoke("Machine Learning")
print(result)


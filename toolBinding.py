from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from rich import print

#custom tools
@tool
def get_length_of_string(text: int) -> int:
    """Returns the length of given string"""
    return len(text)



llm = ChatMistralAI(model = "mistral-small-2506")

llm_with_tool = llm.bind_tools([get_length_of_string])

result = llm.invoke("hello")

result1 = llm_with_tool.invoke("hello")

print(result)
print(result1)


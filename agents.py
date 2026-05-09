from dotenv import load_dotenv
import os
import requests

load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from rich import print
from langchain.agents import create_agent 
from langchain.agents.middleware import wrap_tool_call



# Tool that help to get the weather from using agent


@tool 
def get_weather(city: str) -> str:
    """Get current weather of a city"""
    
    api_key = os.getenv("OPENWEATHER_API_KEY")
    #print(api_key)
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={api_key}&units=metric"
    
    response = requests.get(url)
    data = response.json()
    
    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'Could not fetch weather')}"
    
    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]
    
    return f"Weather in {city}: {desc}, {temp}°C"


# Tool that is used to get the current news from any city 


tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city: str) -> str:
    """Get latest news about a city"""
    
    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth="basic",
        max_results=3
    )
    
    results = response.get("results", [])
    
    if not results:
        return f"No news found for {city}"
    
    news_list = []
    
    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")
        
        news_list.append(
            f"- {title}\n  🔗 {url}\n  📝 {snippet[:100]}..."
        )
    
    return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)


# Only for the testing purpose of tools

# print("::::::::::::::::::::::::Temperature of city :::::::::::::::::::::::")

# print(get_news.invoke("Ghaziabad"))

# print("::::::::::::::::::::::::News of city :::::::::::::::::::::::")

# print(get_weather.invoke("Ghaziabad"))

llm = ChatMistralAI(model="mistral-small-2506")

tools = {
    "get_weather" : get_weather,
    "get_news" : get_news
}

llm_with_tools = llm.bind_tools([get_weather,get_news])

# Agent loop 


messages = []

print("City Intelligence Agent which can tells weather and current news of a particular city")

print("Write 'exit' for break out from the system ")

while True:
    user_inpt = input("Enter your city : ")
    if user_inpt.lower() == "exit":
        break
    messages.append(HumanMessage(content=user_inpt))

    while True:
        result = llm_with_tools.invoke(messages)
        messages.append(result)

        if result.tool_calls:
            for EachToolCall in result.tool_calls:
                tool_name = EachToolCall["name"]

                confirm = input(f"Are you agree with using this tool {tool_name} write for yes/no : ")
                if confirm == "no":
                    print("Calling denied for tool.")
                    break

                tool_result = tools[tool_name].invoke(EachToolCall)
                messages.append(ToolMessage(
                    content=tool_result,
                    tool_call_id = EachToolCall['id']
                ))
            continue
        else:
            print("\n Final Answer : \n")
            print(result.content)
            print("\n"+"="*50 + "\n")
            break



    
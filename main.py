from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_openrouter import ChatOpenRouter
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

tavily_search = TavilySearch()

def main():
    print("Hello from langchain-course!")
    
    llm = ChatGroq(model="openai/gpt-oss-120b")
    openrouter_llm = ChatOpenRouter(model_name ="deepseek/deepseek-v4-flash")
    ollama_llm = ChatOllama(model="gemma4:e2b")
    tools = [tavily_search]
    agent = create_agent(model=llm,tools=tools)
    
    response = agent.invoke({"messages": [HumanMessage(content="What is the weather like in Tokyo?")]})
    print(response['messages'][-1].content)

if __name__ == "__main__":
    main()

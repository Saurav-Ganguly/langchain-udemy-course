from dotenv import load_dotenv
from datetime import datetime
from typing import List
from pydantic import BaseModel, Field
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_openrouter import ChatOpenRouter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langchain.agents.structured_output import ToolStrategy



class Source (BaseModel):
    """
    Schema for the source used the agent
    """
    name : str = Field(description="Name of the data source")
    url : str = Field(description="URL of the data source",default="NA")

class AgentResponse (BaseModel):
    """
    Schema for the response used the agent to ensure that the agent returns a response that can be parsed by the application
    """
    answer : str = Field(description="The agents answer to the query")
    sources : List[Source] = Field(default_factory=list, description="The sources used by the agent to answer the query")

tavily_search = TavilySearch()

def main():
    print("Hello from langchain-course!")
    
    llm = ChatGroq(model="openai/gpt-oss-120b")
    openrouter_llm = ChatOpenRouter(model_name ="openai/gpt-oss-120b")
    ollama_llm = ChatOllama(model="gemma4:e2b")
    google_llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")
    tools = [tavily_search]
    agent = create_agent(model=openrouter_llm,tools=tools, response_format=ToolStrategy(AgentResponse))
    #add proper date time
    response = agent.invoke({"messages": [HumanMessage(content=f"What is the weather like in Tokyo right now {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}?")]})
    print(response)

if __name__ == "__main__":
    main()

from langchain_openrouter import ChatOpenRouter
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from dotenv import load_dotenv
import os

load_dotenv()
os.getenv("OPENROUTER_API_KEY")


# Initialize the LLM
llm = ChatOpenRouter(model="gpt-4o", temperature=0.9, max_tokens=2048)


# Define the tool
search_tool = TavilySearch(
    search_depth="basic",
    max_results=5,
)

# Initialize the agent with the tool
agent = create_agent(
    tools=[search_tool],
    model=llm,
)
# Run the agent with a user query
# query = "What are the latest trends in artificial intelligence?"
query ={"messages": [{"role": "user", "content": "What are the latest trends in artificial intelligence?"}]}


# 2. Create a wrapper tool with a custom formatting function
@tool
def optimized_search(query: str) -> str:
    """Searches the web and returns a clean, bulleted list of results."""
    # Call the actual tool
    raw_results = search_tool.invoke(query)
    
    # Format into a clean string
    formatted_results = []
    for res in raw_results:
        formatted_results.append(
            f"Title: {res['title']}\nSource: {res['url']}\nContent: {res['content']}\n"
        )
    
    return "\n---\n".join(formatted_results)

print(agent.invoke(query))

# readMe = """
# In this code, we initialize a ChatOpenRouter LLM and a TavilySearch tool. 
# We then create an agent that has access to the search tool. 
# The optimized_search function is a wrapper around the TavilySearch tool that formats the results into a clean, bulleted list. 
# Finally, we invoke the agent with a user query and print the results."""
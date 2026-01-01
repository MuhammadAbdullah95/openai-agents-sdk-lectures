import os
from agents import Agent, Runner, OpenAIChatCompletionsModel, trace, function_tool, SQLiteSession
from agents.run import RunConfig
from openai.types.responses import ResponseTextDeltaEvent
from openai import AsyncOpenAI
from dotenv import load_dotenv
import asyncio
from tavily import TavilyClient



load_dotenv()

@function_tool
def get_weather(city):
    """Get the weather in a city.
    args:
        city (str): The name of the city.
    """
    return f"The weather in {city} is sunny."

@function_tool
def get_population(city):
    """Get the population of a city.
    args:
        city (str): The name of the city.
    """
    return f"The population of {city} is 1000000."

@function_tool
async def web_search(query: str):
    """Search the web for information.
    args:
        query (str): The search query.
    """
    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = tavily_client.search(query)
    return response

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

client = AsyncOpenAI(api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1")

model = OpenAIChatCompletionsModel(openai_client=client, model="mistralai/devstral-2512:free")

config = RunConfig(model=model, model_provider=client)

session = SQLiteSession(session_id="test", db_path="test.db")


agent = Agent(name="Sample-Agent", instructions="You are a helpful research assistant.Help the user to find the information they need. Use Web Search Tool to do search on the internet and summarize it and then provide it to the user. Also Mention the resources and there links from where you have found the information. Below the summarized Info just as a referece", tools=[get_weather, get_population, web_search])

# async def main():
#     with trace("Streaming-agent"):
#         result = Runner.run_streamed(starting_agent=agent, input="Write an essay on the topic I love my Country.")
#         async for event in result.stream_events():
#              if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
#                 print(event.data.delta, end="", flush=True)
            
async def main(query: str):
    with trace("Async-agent"):
        result = await Runner.run(starting_agent=agent, input=query, run_config=config ,max_turns=5, session=session)
        print(result.final_output)
if __name__ == "__main__":
    question: str = input("Enter Your Question? ")
    asyncio.run(main(question))

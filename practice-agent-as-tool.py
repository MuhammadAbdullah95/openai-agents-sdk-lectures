import os
from agents import Agent, function_tool, OpenAIChatCompletionsModel, trace, SQLiteSession, Runner
from agents.run import RunConfig
from openai import AsyncOpenAI
import asyncio
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

client = AsyncOpenAI(api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1")

model = OpenAIChatCompletionsModel(openai_client=client, model="mistralai/devstral-2512:free")

config = RunConfig(model=model, model_provider=client)

session = SQLiteSession(session_id="test", db_path="test.db")

Spanish_Agent = Agent(name="Spanish_Agent", instructions="You are a helpful assistant who can answer questions in Spanish.", model=model)

French_Agent = Agent(name="French_Agent", instructions="You are a helpful assistant who can answer questions in French.", model=model)


triage_agent = Agent(name="triage-agent", instructions="You are a Helpful Assistant.", tools=  [Spanish_Agent.as_tool(
            tool_name="translate_to_spanish",
            tool_description="Translate the user's message to Spanish",
        ),
        French_Agent.as_tool(
            tool_name="translate_to_french",
            tool_description="Translate the user's message to French",
        )])


async def main(query: str):
    with trace("Async-agent"):
        result = await Runner.run(starting_agent=triage_agent, input=query, run_config=config ,max_turns=5, session=session)
        print(result.final_output)
if __name__ == "__main__":
    question: str = input("Enter Your Question? ")
    asyncio.run(main(question))
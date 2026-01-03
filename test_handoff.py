import os
import asyncio
from dataclasses import dataclass
from agents import Agent, Runner, OpenAIChatCompletionsModel, RunContextWrapper, trace, function_tool, SQLiteSession, set_tracing_disabled, handoff
from openai import AsyncOpenAI
from agents.run import RunConfig
from dotenv import load_dotenv 

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

client = AsyncOpenAI(api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1")

model = OpenAIChatCompletionsModel(openai_client=client, model="mistralai/devstral-2512:free")

config = RunConfig(model=model, model_provider=client)



billing_agent = Agent(name="Billing agent", instructions="You are a billing agent. Your task is to process the billing details of the user. Confirm completion.", model=model)
refund_agent = Agent(name="Refund agent", instructions="You are a refund agent. Your task is to process the refund details of the user. Confirm completion.", model=model)


triage_agent = Agent(name="Triage agent", instructions="You are a triage agent. Your task is to process the triage details of the user. Confirm completion.", handoffs=[billing_agent, handoff(refund_agent)])

result = Runner.run_sync(starting_agent=triage_agent, input="I want to refund my order", run_config=config)

print(result.final_output)

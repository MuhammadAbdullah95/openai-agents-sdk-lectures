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
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

client = AsyncOpenAI(api_key=GEMINI_API_KEY, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

model = OpenAIChatCompletionsModel(openai_client=client, model="gemini-2.5-flash")

config = RunConfig(model=model, model_provider=client)



billing_agent = Agent(name="Billing agent", instructions="You are a billing agent. Your task is to process the billing details of the user. Confirm completion.", model=model)
refund_agent = Agent(name="Refund agent", instructions="You are a refund agent. Your task is to process the refund details of the user. Confirm completion.", model=model)


triage_agent = Agent(name="Triage agent", instructions="You are a triage agent. Your task is to process the triage details of the user. Confirm completion.", handoffs=[billing_agent, handoff(refund_agent)])

result = Runner.run_sync(starting_agent=triage_agent, input="I want to refund my order", run_config=config)

print(result.final_output)
# import asyncio
# import os
# from dotenv import load_dotenv, find_dotenv
# from openai import AsyncOpenAI
# from agents import Agent, Runner, function_tool, handoff

# _ = load_dotenv(find_dotenv())
# client = AsyncOpenAI(api_key=os.getenv("GEMINI_API_KEY"), base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

# # --- MOCK DATA ---
# MOCK_FILES = {
#     "report.txt": "Project Alpha is delayed by 2 weeks. Budget is 40% used. Vendor latency is a high risk."
# }

# # --- TOOLS ---

# @function_tool
# def read_document(filename: str) -> str:
#     """Reads the content of a file."""
#     print(f"\n📂 [Reader] Reading file: {filename}...")
#     return MOCK_FILES.get(filename, "Error: File not found.")

# @function_tool
# def save_file(filename: str, content: str) -> str:
#     """Saves text content to a specific file."""
#     print(f"\nCc [Writer] Saving to '{filename}':\n{content}")
#     return "Success: File saved."

# # --- AGENTS ---

# # 3. The Final Step: Writer
# # Receives the summary and saves it.
# writer_agent = Agent(
#     name="Writer",
#     instructions="You are a file system administrator. Receive the summary text and use the `save_file` tool to save it to 'summary.txt'.",
#     tools=[save_file]
# )

# # 2. The Processor: Summarizer
# # Hands off to the Writer instead of replying to the user.
# summarizer_agent = Agent(
#     name="Summarizer",
#     instructions="""
#     You are a middleware agent. 
#     1. Read the file content from the history.
#     2. Generate a summary.
#     3. IMMEDIATELY call the handoff tool to send the summary to the Writer. 
#     DO NOT output the summary as a final message. Pass control to the Writer instantly.
#     """,
#     handoffs=[handoff(writer_agent)]
# )

# # 1. The Entry Point: Reader
# # Hands off to the Summarizer.
# reader_agent = Agent(
#     name="Reader",
#     instructions="""
#     You are a retriever. 
#     1. Read the requested file.
#     2. Handoff to the Summarizer agent.
#     """,
#     tools=[read_document],
#     handoffs=[handoff(summarizer_agent)]
# )

# # --- RUNNER ---

# async def main():
#     print("🤖 Pipeline Started: Reader -> Summarizer -> Writer\n")
    
#     result = await Runner.run(
#         reader_agent,
#         "Process report.txt",
#         run_config=config,
#     )
    
#     print(f"\n✅ Final Output:\n{result.final_output}")
#     print("\nLast Agent: ",result.last_agent.name)

if __name__ == "__main__":
    asyncio.run(main())
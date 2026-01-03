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

@function_tool
def read_file(file_path: str):
    """Reads a file and returns its contents.
    args:
        file_path: Path to the file to read.
    """
    with open(file_path, "r") as f:
        return f.read()

@function_tool
def write_file(file_path: str, content: str):
    """Writes a file with the given content.
    args:
        file_path: Path to the file to write.
        content: Content to write to the file.
    """
    with open(file_path, "w") as f:
        f.write(content)



writer_agent = Agent(
    name="writer",
    instructions="You are a file writing specialist. Your task is to save provided content to a specific file. Use the 'write_file' tool to write the data. If no filename is specified, generate a meaningful one based on the content context (e.g., 'summary.txt'). Confirm completion.",
    model=model,
    tools=[write_file]
)

summarizer_agent = Agent(
    name="summarizer",
    instructions="You are an expert summarizer. Your goal is to analyze the provided text and produce a clear, concise summary highlighting key points. After generating the summary, immediately handoff to the 'writer_agent' to save the summary to a file. Provide the writer with the summary content and a suggested filename (e.g., 'summary.txt').",
    model=model,
    handoff_description="Delegate to this agent to summarize text content.",
    handoffs=[handoff(writer_agent)],
    # tools=[write_file]
)

orchestrator = Agent(
    name="orchestrator",
    instructions="You are the lead assistant. If the user asks to process a file (e.g., summarize it), you MUST FIRST read the file content using the 'read_file' tool. Once you have the content, delegate the actual processing to the appropriate specialist (like the 'summarizer'). Do not pass just the filename; pass the actual file content to the specialist.",
    handoffs=[handoff(summarizer_agent)],
    tools=[read_file]
)


async def main():
    with trace("multi-step"):
        result = await Runner.run(starting_agent=orchestrator, input="Summarize the document 'test.txt', and then write it in a file.", run_config=config)
        print(result.final_output)

    # with trace("writer-agent"):
    #     result = await Runner.run(starting_agent=writer_agent, input=result.final_output, run_config=config)
    #     print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
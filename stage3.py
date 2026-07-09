import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM
from crewai.tools import tool

load_dotenv()

llm = LLM(
    model="huggingface/together/meta-llama/Llama-3.3-70B-Instruct",
    api_key=os.getenv("API_KEY")  
)

@tool("add_tool")
def add(num1: float, num2: float) -> float:
    """Adds two numbers and returns the results."""
    return num1 + num2

@tool("subtract_tool")
def subtract(num1: float, num2: float) -> float:
    """Subtracts the second number from the first and returns the result."""
    return num1 - num2

@tool("multiply_tool")
def multiply(num1: float, num2: float) -> float:
    """Multiplies two numbers and returns the result."""
    return num1 * num2

@tool("division_tool")
def divide(num1: float, num2: float) -> float:
    """divide first number from the second number and returns the result."""
    return num1 / num2


math_agent = Agent(
    role = "Math Expert", 
    goal = "Solve math problems by performing arithmetic operations. Calculate the results of {question}",
    backstory="A skilled mathematician who can perform addition, subtraction, multiplication, and division with precision and efficiency.",
    tools = [add, subtract, multiply, divide],
    llm = llm
)

task = Task(
    description = "Calculate the result of {question}", 
    expected_output = "A single number as the final result",
    agent = math_agent 
)

crew = Crew(
    agents = [math_agent],
    tasks = [task], 
    verbose = True
)

result = crew.kickoff(
    inputs = {'question': 'Add 5 and 7 mulitply by 12 and divide by 2'}
)
print(result)

import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM

load_dotenv()

llm = LLM(
    model="huggingface/together/meta-llama/Llama-3.3-70B-Instruct",
    api_key=os.getenv("API_KEY")  
)

qa_agent = Agent(
    role = "Question Answering Chatbot", 
    goal = "Provide accurate, concise answeres to user question:{question}",
    backstory="You serve as a reliable guide to help users navigate information overload and find trustworthy answers.",
    tools = [],
    llm = llm
)

qa_task = Task(
    description = "Answer the user's question, ensuring clarity, accuracy, and relevance.",
    expected_output = "A clear and concise answer addressing the user's question with support from credible sources.",
    agent = qa_agent 
)

crew = Crew(
    agents = [qa_agent],
    tasks = [qa_task], 
    verbose = True
)

results = crew.kickoff(inputs={'question': 'what is agentic AI?'})
print(results)
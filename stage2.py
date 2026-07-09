import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM
from crewai_tools import PDFSearchTool

load_dotenv()

llm = LLM(
    model="huggingface/together/meta-llama/Llama-3.3-70B-Instruct",
    api_key=os.getenv("API_KEY")  
)


pdf_rag_tool = PDFSearchTool(
    pdf='ResearchPaper.pdf',
    config={
        "embedding_model": {
            "provider": "sentence-transformer",
            "config": {
                "model": "all-MiniLM-L6-v2",
            },
        },
    }
)

researacher = Agent(
    role = "Information Research Assistant", 
    goal = "Extract relevant information from documents to support user query: {query}",
    backstory="You are a skilled at analyzing documents and finding key insights quickly and efficiently.",
    tools = [pdf_rag_tool],
    llm = llm
)

writer = Agent(
    role = "Content Generation Assistant", 
    goal = "Create clear, engaging, and well-structured written content related to the user's query: {query}",
    backstory="You are passionate about turning ideas and facts into compelling, easy to understand content that resonates with the audience.",
    tools = [],
    llm = llm 
)

research_task = Task(
    description = "Analyze the provided documents and extract key facts, statistics, and insigts related to the user's query.",
    expected_output = "A structured list or summary of important findings, categorized by subtopics or themes.",
    agent = researacher 
)

writer_task = Task(
    description = "Use the extracted research findings to create a well-written report that effectively communicates the information to the user.",
    expected_output = "A polished, three section report in markdown format with an introduction, main content, and conclusion, ensuring clarity and engagement.",
    output_file = 'report.md',
    agent = writer 
)

crew = Crew(
    agents = [researacher, writer],
    tasks = [research_task, writer_task],
    verbose = True
)

results = crew.kickoff(
    inputs={'query': 'what are the techniques to that can be used for inverse design of nanophotonics?'})
print(results)
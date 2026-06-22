from datetime import datetime
from typing import List

from pydantic import BaseModel

from langchain.tools import tool

from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_community.vectorstores import FAISS

from langchain_classic.agents import (
    create_tool_calling_agent,
    AgentExecutor,
)
# ==================================
# MODEL
# ==================================

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)
# ==================================
# MEMORY
# ==================================

chat_history = InMemoryChatMessageHistory()
# ==================================
# LOAD VECTOR DATABASE
# ==================================

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_db = FAISS.load_local(
    "hr_vector_db",
    embeddings,
    allow_dangerous_deserialization=True
)
# ==================================
# RETRIEVER
# ==================================

retriever = vector_db.as_retriever(
    search_kwargs={"k": 3}
)
# ==================================
# EXPERIENCE CALCULATOR TOOL
# ==================================

@tool
def experience_calculator(start_year: int) -> str:
    """Calculate total years of experience from the candidate's start year."""

    years = datetime.now().year - start_year

    return f"{years} years of experience"
# ==================================
# ELIGIBILITY CHECKER TOOL
# ==================================

@tool
def eligibility_checker(skills: str) -> str:
    """Check whether a candidate has the required skills."""

    required = {"python", "sql", "git"}

    candidate = {
        skill.strip().lower()
        for skill in skills.split(",")
    }

    missing = required - candidate

    if not missing:
        return "Eligible"

    return "Not Eligible. Missing: " + ", ".join(missing)



# ==================================
# COMPANY POLICY SEARCH TOOL (RAG)
# ==================================

@tool
def company_policy_search(question: str) -> str:
    """Search company HR policies, employee handbook,
    leave policy, notice period, work-from-home policy,
    and job descriptions."""

    docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = f"""
Answer the question only using the provided context.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    return response.content



# ==================================
# INTERVIEW QUESTION GENERATOR
# ==================================

@tool
def interview_questions(role: str) -> str:
    """Generate 5 interview questions for a given job role."""

    prompt = f"""
Generate 5 interview questions for a {role} position.
"""

    response = llm.invoke(prompt)

    return response.content

tools = [
    experience_calculator,
    eligibility_checker,
    company_policy_search,
    interview_questions,
]

# ==================================
# AGENT PROMPT
# ==================================

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an HR Recruitment Assistant.

Always use the available tools whenever they are relevant.

Rules:
- Questions about experience → use experience_calculator
- Questions about eligibility or required skills → use eligibility_checker
- Questions about company policies, notice period, leave policy, working hours, or job descriptions → use company_policy_search
- Requests for interview questions → use interview_questions

Do not answer from your own knowledge when a relevant tool exists.
"""
    ),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}")
])

# ==================================
# AGENT
# ==================================

agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)

# ==================================
# STRUCTURED OUTPUT
# ==================================

class Candidate(BaseModel):
    name: str
    experience: int
    skills: List[str]

structured_llm = llm.with_structured_output(
    Candidate
)
# ==================================
# CHAT LOOP
# ==================================

print("=" * 60)
print("HR RECRUITMENT ASSISTANT")
print("=" * 60)

while True:
    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    if user_input.lower().startswith("resume:"):
        resume = user_input.replace("resume:", "").strip()

        candidate = structured_llm.invoke(
            f"Extract Name, Experience and Skills from this resume:\n\n{resume}"
        )

        print("\nCandidate Details:")
        print(candidate)

        continue

    response = agent_executor.invoke({
        "input": user_input
    })

    print("\nAssistant:", response["output"])
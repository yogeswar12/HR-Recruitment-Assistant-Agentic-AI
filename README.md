# 🤖 HR Recruitment Assistant (Agentic AI)

An AI-powered HR Recruitment Assistant built using LangChain, Ollama, FAISS, RAG, and Tool Calling Agents.

## 🚀 Features

- 📄 Resume Information Extraction (Structured Output)
- 🧠 Tool Calling Agent
- 🔍 Company Policy Search using RAG
- 📚 FAISS Vector Database
- 📑 HR Document Retrieval
- 👨‍💼 Candidate Eligibility Checker
- 📈 Experience Calculator
- ❓ Interview Question Generator

## 🛠️ Tech Stack

- Python
- LangChain
- Ollama
- Qwen2.5:3B
- Nomic Embed Text
- FAISS
- Pydantic
- RAG
- Tool Calling Agents

## 📂 Project Structure

```text
HR_Recruitment_Assistant/
│
├── documents/
│   ├── EmployeeHandbook.txt
│   ├── LeavePolicy.txt
│   └── PythonDeveloperJD.txt
│
├── create_vector_db.py
├── hr_agent.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation

```bash
git clone <repository-url>

cd HR_Recruitment_Assistant

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt
```

## ▶️ Create Vector Database

```bash
python create_vector_db.py
```

## ▶️ Run

```bash
python hr_agent.py
```

## 💡 Example Queries

- What is the notice period?
- I started working in 2020.
- Check my eligibility with Python, SQL, Git.
- Generate interview questions for Python Developer.

## 📚 Concepts Used

- LangChain Agents
- Tool Calling
- Retrieval-Augmented Generation (RAG)
- FAISS Vector Search
- Embeddings
- Structured Output
- Pydantic Models
- Prompt Engineering

---

Built for learning Agentic AI using local LLMs with Ollama.
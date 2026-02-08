# 🤖 Ollama Python Coding Agent

A lightweight, local AI coding agent powered by [Ollama](https://ollama.ai) with a Google GenAI-compatible interface.

## ✨ Features

- **Local LLM** - Runs entirely on your machine using Ollama
- **Function Calling** - Real tool execution, not just text descriptions
- **Agentic Loop** - Multi-step reasoning with automatic tool chaining
- **Google GenAI Compatible** - Familiar API if you've used `google.generativeai`

## 🛠️ Available Tools

| Tool | Description |
|------|-------------|
| `get_files_info` | List files and directories |
| `get_file_content` | Read file contents |
| `write_file` | Create or overwrite files |
| `run_python_file` | Execute Python scripts |

## 🚀 Quick Start

### Prerequisites

- [uv](https://docs.astral.sh/uv/) - Fast Python package manager
- [Ollama](https://ollama.ai) running locally
- A model with tool support (e.g., `llama3.1:8b`)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ollama-coding-agent.git
cd ollama-coding-agent

# Install dependencies with uv
uv sync
```

### Usage

```bash
# Ask a question about code
uv run main.py "what files are in the pkg directory?"

# Fix a bug
uv run main.py "the calculator gives wrong result for 3+7*2, can you fix it?"

# Verbose mode
uv run main.py "explain how render.py works" --verbose
```

## 📁 Project Structure

```
├── main.py              # Entry point - agentic loop
├── ollama_wrapper.py    # Google GenAI-compatible Ollama wrapper
├── call_function.py     # Function dispatcher
├── config.py            # Configuration
├── pyproject.toml       # Dependencies (uv)
├── functions/           # Tool implementations
│   ├── get_files_info.py
│   ├── get_file_content.py
│   ├── write_file.py
│   └── run_python_file.py
└── calculator/          # Example project for testing
```

## 🔧 Configuration

Create a `.env` file:

```env
OLLAMA_API_URL=http://localhost:11434
```

For Docker:

```env
OLLAMA_API_URL=http://host.docker.internal:11434
```

## 💡 How It Works

```
User Prompt → Ollama (with tools) → Function Calls → Execute → Loop → Final Answer
```

1. User sends a prompt
2. Model decides which tools to call
3. Agent executes tools, returns results
4. Loop continues until model provides final answer

## 📝 License

MIT

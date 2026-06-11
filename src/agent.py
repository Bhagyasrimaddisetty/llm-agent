"""
LangChain AI Agent with tool-use capabilities.
Run: python src/agent.py
"""

import os
import json
import math
import datetime
import requests
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_community.llms import HuggingFaceHub
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory

# ── Tools ──────────────────────────────────────────────────────

def calculator_tool(expression: str) -> str:
    """Safely evaluates a mathematical expression."""
    try:
        allowed = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        allowed.update({"abs": abs, "round": round, "pow": pow})
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error evaluating expression: {str(e)}"

def datetime_tool(query: str) -> str:
    """Returns current date and time information."""
    now = datetime.datetime.now()
    return (
        f"Current date: {now.strftime('%A, %B %d, %Y')}\n"
        f"Current time: {now.strftime('%H:%M:%S')}\n"
        f"Day of year: {now.timetuple().tm_yday}\n"
        f"Week number: {now.isocalendar()[1]}"
    )

def text_analyser_tool(text: str) -> str:
    """Analyses text and returns word count, sentence count, and key stats."""
    words = text.split()
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    unique_words = set(w.lower().strip(".,!?;:") for w in words)
    avg_word_len = sum(len(w) for w in words) / len(words) if words else 0
    return json.dumps({
        "word_count": len(words),
        "sentence_count": len(sentences),
        "unique_words": len(unique_words),
        "avg_word_length": round(avg_word_len, 2),
        "estimated_read_time_seconds": round(len(words) / 3.5),
    }, indent=2)

def ai_knowledge_tool(topic: str) -> str:
    """Provides definitions and explanations for common AI/ML concepts."""
    knowledge_base = {
        "machine learning": "Machine learning is a subset of AI that enables systems to learn patterns from data and improve performance without explicit programming.",
        "deep learning": "Deep learning uses multi-layer neural networks to learn hierarchical representations of data, excelling at image, speech, and text tasks.",
        "neural network": "A neural network is a series of algorithms modeled on the human brain that recognises patterns through machine perception.",
        "nlp": "Natural Language Processing enables computers to understand, interpret, and generate human language using statistical and deep learning methods.",
        "rag": "Retrieval-Augmented Generation (RAG) enhances LLM responses by retrieving relevant context from an external knowledge base before generating an answer.",
        "transformer": "A transformer is a neural architecture using self-attention to process sequences in parallel, forming the basis of modern LLMs like GPT and BERT.",
        "langchain": "LangChain is a framework for building LLM-powered applications with tools for chaining prompts, managing memory, and integrating data sources.",
        "faiss": "FAISS (Facebook AI Similarity Search) is a library for efficient similarity search and clustering of dense vectors, used in RAG pipelines.",
        "fine-tuning": "Fine-tuning adapts a pre-trained model to a specific downstream task by further training on a smaller, task-specific dataset.",
        "prompt engineering": "Prompt engineering is the discipline of crafting effective inputs to language models to produce accurate, relevant, and useful outputs.",
        "embedding": "An embedding is a dense numerical vector representation of data (text, images) in a continuous space where similar items are closer together.",
        "generative ai": "Generative AI refers to AI systems that can create new content — text, images, code, audio — by learning patterns from training data.",
    }
    key = topic.lower().strip()
    for k, v in knowledge_base.items():
        if k in key or key in k:
            return v
    return f"No specific entry found for '{topic}'. Try: machine learning, deep learning, NLP, RAG, transformer, LangChain, fine-tuning, prompt engineering, embeddings, generative AI."

def unit_converter_tool(query: str) -> str:
    """Converts common units. Format: '<value> <from_unit> to <to_unit>'"""
    try:
        parts = query.lower().replace(" to ", "|").split("|")
        if len(parts) != 2:
            return "Format: '<value> <from_unit> to <to_unit>' e.g. '5 km to miles'"
        val_unit = parts[0].strip().split()
        value = float(val_unit[0])
        from_unit = val_unit[1] if len(val_unit) > 1 else ""
        to_unit = parts[1].strip()

        conversions = {
            ("km", "miles"): 0.621371, ("miles", "km"): 1.60934,
            ("kg", "lbs"): 2.20462,   ("lbs", "kg"): 0.453592,
            ("c", "f"): lambda x: x * 9/5 + 32,
            ("f", "c"): lambda x: (x - 32) * 5/9,
            ("m", "ft"): 3.28084,     ("ft", "m"): 0.3048,
        }
        key = (from_unit, to_unit)
        if key in conversions:
            conv = conversions[key]
            result = conv(value) if callable(conv) else value * conv
            return f"{value} {from_unit} = {round(result, 4)} {to_unit}"
        return f"Conversion from {from_unit} to {to_unit} not supported. Available: km/miles, kg/lbs, C/F, m/ft."
    except Exception as e:
        return f"Error: {str(e)}"


# ── Agent setup ────────────────────────────────────────────────

TOOLS = [
    Tool(name="Calculator",      func=calculator_tool,    description="Evaluate mathematical expressions. Input: a math expression like '2 + 2' or 'sqrt(16)'."),
    Tool(name="DateTime",        func=datetime_tool,      description="Get current date and time information. Input: any query about date/time."),
    Tool(name="TextAnalyser",    func=text_analyser_tool, description="Analyse text for word count, sentence count, and reading stats. Input: the text to analyse."),
    Tool(name="AIKnowledge",     func=ai_knowledge_tool,  description="Get definitions and explanations of AI/ML concepts. Input: a concept name like 'RAG' or 'transformer'."),
    Tool(name="UnitConverter",   func=unit_converter_tool,description="Convert units. Input format: '<value> <from_unit> to <to_unit>' e.g. '10 km to miles'."),
]

REACT_PROMPT = PromptTemplate.from_template("""You are a helpful AI assistant with access to tools.

Available tools:
{tools}

Tool names: {tool_names}

Conversation history:
{chat_history}

Use this format:
Question: the input question
Thought: think about what to do
Action: tool name (one of [{tool_names}])
Action Input: input for the tool
Observation: tool result
... (repeat Thought/Action/Observation as needed)
Thought: I now have the final answer
Final Answer: the answer to the question

Question: {input}
{agent_scratchpad}""")

def run_demo():
    """Run a demo of the agent without requiring an API token."""
    print("=" * 60)
    print("  LangChain AI Agent — Tool-Use Demo")
    print("=" * 60)
    print("\nRunning demo queries using direct tool calls:\n")

    demos = [
        ("Calculator",    "sqrt(144) + 2**8",              "Math calculation"),
        ("DateTime",      "what is today",                  "Date & time lookup"),
        ("AIKnowledge",   "RAG",                            "AI concept lookup"),
        ("TextAnalyser",  "Machine learning is fascinating. It enables systems to learn from data. Models improve over time.", "Text analysis"),
        ("UnitConverter", "100 km to miles",                "Unit conversion"),
    ]

    for tool_name, query, description in demos:
        tool = next(t for t in TOOLS if t.name == tool_name)
        result = tool.func(query)
        print(f"[{description}]")
        print(f"  Query : {query}")
        print(f"  Result: {result}\n")

def run_interactive(hf_token: str):
    """Run the full agent with LLM reasoning."""
    print("\n[Agent] Initialising LLM...")
    llm = HuggingFaceHub(
        repo_id="google/flan-t5-large",
        huggingfacehub_api_token=hf_token,
        model_kwargs={"temperature": 0.1, "max_new_tokens": 200}
    )
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=False)
    agent = create_react_agent(llm, TOOLS, REACT_PROMPT)
    executor = AgentExecutor(agent=agent, tools=TOOLS, memory=memory, verbose=True, max_iterations=4, handle_parsing_errors=True)

    print("\n[Agent] Ready! Type 'quit' to exit.\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue
        try:
            result = executor.invoke({"input": query})
            print(f"\nAgent: {result.get('output', 'No response')}\n")
        except Exception as e:
            print(f"Agent error: {e}\n")

if __name__ == "__main__":
    import sys
    hf_token = os.environ.get("HUGGINGFACEHUB_API_TOKEN", "")
    if "--demo" in sys.argv or not hf_token:
        print("\nTip: set HUGGINGFACEHUB_API_TOKEN env var to run full agent mode.")
        print("Running demo mode (direct tool calls, no LLM required).\n")
        run_demo()
    else:
        run_interactive(hf_token)

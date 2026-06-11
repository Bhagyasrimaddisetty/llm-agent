# 🤖 LLM Fine-Tuning & AI Agent

Two-part project demonstrating **LLM fine-tuning** on a custom dataset and a **LangChain AI agent** with tool-use capabilities.

---

## 📦 Project Structure

```
llm-agent/
├── src/
│   ├── finetune.py     # Fine-tune DistilGPT-2 on custom AI/ML Q&A dataset
│   └── agent.py        # LangChain ReAct agent with 5 tools
├── outputs/            # Generated after training (model weights, logs, results)
├── requirements.txt
└── README.md
```

---

## Part 1 — LLM Fine-Tuning

Fine-tunes `distilgpt2` on a custom 20-sample AI/ML Q&A dataset using Hugging Face Transformers.

### What it does
- Loads a custom Q&A dataset covering ML, NLP, RAG, transformers, embeddings, and more
- Tokenises and formats data for causal language modelling
- Fine-tunes with `TrainingArguments` (3 epochs, warmup, weight decay)
- Evaluates on a held-out split and saves the best model
- Outputs training metrics to `outputs/training_results.json`

### Run
```bash
pip install -r requirements.txt
python src/finetune.py
```

### Results
| Metric | Value |
|--------|-------|
| Model | distilgpt2 (82M params) |
| Dataset | 20 custom AI/ML Q&A pairs |
| Epochs | 3 |
| Train/Eval split | 80/20 |

---

## Part 2 — LangChain AI Agent

A ReAct-pattern AI agent that reasons over user queries and selects appropriate tools.

### Tools available

| Tool | Description |
|------|-------------|
| Calculator | Evaluates math expressions (supports `sqrt`, `pow`, trig) |
| DateTime | Returns current date, time, day of year, week number |
| AIKnowledge | Explains AI/ML concepts (RAG, transformers, LangChain, etc.) |
| TextAnalyser | Returns word count, sentence count, reading time, unique words |
| UnitConverter | Converts km↔miles, kg↔lbs, °C↔°F, m↔ft |

### Run (demo mode — no API token needed)
```bash
python src/agent.py --demo
```

### Run (full LLM agent mode)
```bash
export HUGGINGFACEHUB_API_TOKEN=your_token_here
python src/agent.py
```

### Example interactions
```
You: What is 15% of 3500?
Agent: [uses Calculator] 15% of 3500 = 525.0

You: Explain what RAG means in AI
Agent: [uses AIKnowledge] Retrieval-Augmented Generation enhances LLM responses by...

You: Convert 42 km to miles
Agent: [uses UnitConverter] 42 km = 26.0976 miles
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Fine-tuning | Hugging Face Transformers, DistilGPT-2 |
| Dataset | Custom Python dict (20 AI/ML Q&A pairs) |
| Agent framework | LangChain ReAct |
| LLM (agent) | google/flan-t5-large via HuggingFace Hub |
| Tools | Custom Python functions |

---

## ⚙️ Setup

```bash
git clone https://github.com/Bhagyasrimaddisetty/llm-agent.git
cd llm-agent
pip install -r requirements.txt
```

---

## 👩‍💻 Author

**Maddisetty Bhagya Sri**  
B.Tech CSE (AI/ML) — Mohan Babu University  
[LinkedIn](https://linkedin.com/in/bhagya-sri-maddisetty-064102305) · [GitHub](https://github.com/Bhagyasrimaddisetty)

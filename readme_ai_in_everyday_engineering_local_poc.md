# AI in Everyday Engineering — Local POC

A local AI engineering assistant powered by **Ollama**, **Gradio**, and **ChromaDB RAG** for:
- Understanding legacy Java code
- Generating JUnit 5 + Mockito unit tests
- Refactoring Java code
- Reviewing pull request diffs
- Writing PostgreSQL / ANSI SQL queries
- Explaining code in Python, C#, JS/TS, Go, C++, and more

---

## 1. Prerequisites & Ollama Setup

1. **Install Ollama**
   - Download and install Ollama for your OS from [https://ollama.com/download](https://ollama.com/download).
   - Verify the installation in your terminal:
     ```bash
     ollama --version
     ```

2. **Start Ollama & Pull the Default Model**
   - Ensure the Ollama background service is running (or start it manually):
     ```bash
     ollama serve
     ```
   - Pull the default model configured in `app.py` (`llama3.2:latest`):
     ```bash
     ollama pull llama3.2:latest
     ```
   - *(Optional)* Pull a code-specialized model if desired:
     ```bash
     ollama pull qwen2.5-coder:7b
     ```

---

## 2. Python Environment & Dependencies

1. **Create and activate a virtual or Conda environment** *(recommended)*:
   ```bash
   conda create -n ai-eng-poc python=3.11 -y
   conda activate ai-eng-poc
   ```
   *(Or using standard Python `venv`)*:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 3. Run the Application

1. Make sure `app.py` and `rag_memory.py` are in the same project directory.
2. Start the Gradio web app:
   ```bash
   python app.py
   ```
3. Open the local URL printed in the terminal (typically `http://127.0.0.1:7860`) in your browser.
4. Click **Check Ollama Status** at the top of the UI to confirm your model is detected, select a workflow, and click **Run AI Assistant**.

---

## 4. Quick Troubleshooting

- **Ollama Offline / Connection Error:** Run `ollama serve` in a separate terminal and verify `http://localhost:11434` is reachable.
- **Model Not Downloaded:** Run `ollama pull llama3.2:latest` (or match the exact model name shown in `ollama list`).
- **Slow Responses / High RAM Usage:** Lower **Context Window (`num_ctx`)** from `2048` to `1024` in the top control bar.
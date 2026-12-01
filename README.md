# The Price Is Right — Autonomous Multi-Agent Deal Hunter & Hybrid Price Estimator

**The Price Is Right** is an end-to-end autonomous AI/ML system that continuously monitors live online e-commerce RSS feeds, extracts structured product listings, estimates each item's fair market value using a three-model hybrid pricing ensemble, and sends real-time push alerts whenever an item is listed significantly below its predicted worth. Built around a modular multi-agent architecture, the project combines a QLoRA fine-tuned `Llama-3.2-3B` model deployed serverlessly on Modal T4 GPUs, a Retrieval-Augmented Generation (RAG) pipeline backed by `gpt-5.1` and a 20,000-product ChromaDB vector store, and a custom 10-layer residual PyTorch neural network—all orchestrated inside a Gradio dashboard with live agent telemetry and 3D t-SNE embedding visualizations.

---

## Why This Project Stands Out (Recruiter Highlights)

- **Production-Minded Hybrid ML Architecture (Not Just a Prompt Wrapper):** Rather than relying on a single LLM call, the pricing engine fuses three complementary paradigms—**RAG + Frontier LLM** (`0.8`), **QLoRA Fine-Tuned Open-Source LLM** (`0.1`), and a **Custom PyTorch Deep Residual Network** (`0.1`)—balancing semantic market grounding, domain-tuned parametric memory, and fast local neural regression.
- **Serverless GPU MLOps with Modal:** Deployed a 4-bit NF4 quantized `meta-llama/Llama-3.2-3B` LoRA adapter (`Adityab2929-rgb/price-2026-11-22_12.40.43-lite`) onto serverless NVIDIA T4 GPUs with `@modal.enter()` container lifecycle warming, persistent Hugging Face Hub volume caching (`hf-hub-cache`), and scale-to-zero (`MIN_CONTAINERS = 0`) cost optimization.
- **Two Agentic Orchestration Patterns Implemented:** Built both a deterministic pipeline orchestrator (`PlanningAgent`) and an autonomous OpenAI function-calling tool-use loop (`AutonomousPlanningAgent` on `gpt-5.1`) capable of deciding when to scan, appraise, and notify.
- **Structured Outputs & Multi-Provider LLM Routing:** Enforces schema-valid JSON extraction from noisy HTML/RSS scrapes via Pydantic + OpenAI Structured Outputs (`gpt-5-mini`), and routes text normalization across local (`ollama/llama3.2`) or cloud (`groq/openai/gpt-oss-20b`) inference via `litellm` with token and cost tracking.
- **End-to-End Vector Search & Observability:** Indexes 20,000 product embeddings (`all-MiniLM-L6-v2`, 384-dim) in persistent ChromaDB, visualizes semantic category clusters in 3D t-SNE, tracks real discovered deals in `memory.json`, and streams multi-threaded color-coded agent logs into a live Gradio 5 web interface.
- **Parallel Quantitative Evaluation Harness:** Includes a multi-threaded evaluation framework (`agents/evaluator.py`) computing Mean Absolute Error (MAE), MSE, $R^2$, and 95% confidence intervals with interactive Plotly error-trend and parity charts.

---

## System Architecture

```mermaid
flowchart TD
    RSS["DealNews RSS Feeds<br/>(Electronics, Computers, Smart Home)"] --> Scraper["ScrapedDeal (deals.py)<br/>BeautifulSoup HTML Cleaning"]
    Scraper --> Scanner["ScannerAgent (gpt-5-mini)<br/>Pydantic Structured Outputs + Dedup via memory.json"]
    Scanner --> Planner["PlanningAgent / AutonomousPlanningAgent<br/>Orchestration & Tool Calling (gpt-5.1)"]
    Planner --> Pre["Preprocessor (litellm)<br/>ollama/llama3.2 or groq/openai/gpt-oss-20b"]

    Pre --> Specialist["SpecialistAgent (Weight: 0.1)<br/>QLoRA Llama-3.2-3B (4-bit NF4) on Modal T4"]
    Pre --> Frontier["FrontierAgent (Weight: 0.8)<br/>RAG Top-5 (ChromaDB + all-MiniLM-L6-v2) + gpt-5.1"]
    Pre --> DNN["NeuralNetworkAgent (Weight: 0.1)<br/>10-Layer PyTorch Residual MLP + HashingVectorizer"]

    Specialist --> Ensemble["EnsembleAgent<br/>Weighted Price Estimate"]
    Frontier --> Ensemble
    DNN --> Ensemble

    Ensemble --> Threshold{"Discount = Estimate - Price<br/>> $50 Threshold?"}
    Threshold -- Yes --> Messenger["MessagingAgent<br/>Pushover Mobile Alert + memory.json"]
    Threshold -- Yes --> UI["Gradio 5 Dashboard (price_is_right.py)<br/>Live Deals Table, Streaming Logs, 3D t-SNE Plot"]
```

---

## Detailed Breakdown of What Was Built

### 1. Live Deal Discovery & Structured Scraping (`agents/deals.py`, `agents/scanner_agent.py`)
- **`ScrapedDeal` (`agents/deals.py`):** Polls three DealNews RSS feeds (`Electronics`, `Computers`, `Smart Home`), fetches each deal's landing page, strips HTML markup with `BeautifulSoup`, separates `details` and `features`, and bounds field lengths (`title[:100]`, `details[:500]`, `features[:500]`) for prompt efficiency.
- **`ScannerAgent` (`agents/scanner_agent.py`):** Deduplicates newly fetched deals against previously surfaced URLs in `memory.json`, then invokes `gpt-5-mini` (`reasoning_effort="minimal"`) using **OpenAI Structured Outputs** (`DealSelection` / `Deal` Pydantic models). The prompt explicitly instructs the model to extract clean 3–4 sentence product summaries and actual purchase prices (avoiding `"$XXX off"` discount-amount traps) while filtering out invalid `price <= 0` items.

### 2. Text Standardization (`agents/preprocessor.py`)
- **`Preprocessor`:** Normalizes unstructured deal descriptions into a consistent 5-field format (`Title`, `Category`, `Brand`, `Description`, `Details`) matching the distribution used to train the pricing models.
- Uses `litellm.completion`, defaulting to local `ollama/llama3.2` (`http://localhost:11434`) and configurable via `PRICER_PREPROCESSOR_MODEL` (tested with `groq/openai/gpt-oss-20b`), while accumulating `total_input_tokens`, `total_output_tokens`, and `total_cost`.

### 3. Hybrid 3-Model Pricing Ensemble (`agents/ensemble_agent.py`)
Every candidate product description is appraised by three heterogeneous models and combined via:

$$\text{Estimate} = 0.8 \times \text{Frontier}_{\text{RAG}} + 0.1 \times \text{Specialist}_{\text{QLoRA}} + 0.1 \times \text{NeuralNet}_{\text{PyTorch}}$$

1. **`FrontierAgent` — RAG + `gpt-5.1` (`agents/frontier_agent.py`, `Tasks_2.ipynb`):**
   - Built a persistent `ChromaDB` vector database (`products_vectorstore/`, collection `"products"`) populated with **20,000 training products** from the pre-processed Amazon Products dataset (`20,000` train / `1,000` validation / `1,000` test split) spanning 8 categories (`Appliances`, `Automotive`, `Cell_Phones_and_Accessories`, `Electronics`, `Musical_Instruments`, `Office_Products`, `Tools_and_Home_Improvement`, `Toys_and_Games`).
   - Encodes product summaries into 384-dimensional dense vectors using `sentence-transformers/all-MiniLM-L6-v2`.
   - Retrieves the **top 5 nearest neighbors** and their ground-truth prices from ChromaDB and injects them as grounded few-shot context into `gpt-5.1` (`seed=42`, `reasoning_effort="none"`).

2. **`SpecialistAgent` — Fine-Tuned `Llama-3.2-3B` on Modal (`agents/specialist_agent.py`, `pricer_service2.py`, `fine_tuning_train.ipynb`):**
   - Fine-tuned `meta-llama/Llama-3.2-3B` using **QLoRA / PEFT** on the pre-processed Amazon Products dataset via Google Colab (`fine_tuning_train.ipynb`) and published the adapter to Hugging Face Hub (`Adityab2929-rgb/price-2026-11-22_12.40.43-lite`).
   - Iteratively engineered Modal deployment from ephemeral testing (`pricer_ephemeral.py`) and stateless function serving (`pricer_service.py`) to an optimized class-based microservice (`pricer_service2.py`):
     - **4-bit NF4 Quantization:** `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")`.
     - **Cold-Start Optimization:** `@modal.enter()` loads the tokenizer, quantized base model, and PEFT adapter once per container lifecycle, backed by a persistent Modal `Volume("hf-hub-cache")` and `MIN_CONTAINERS = 0` scale-to-zero.

3. **`NeuralNetworkAgent` — Deep Residual PyTorch MLP (`agents/neural_network_agent.py`, `agents/deep_neural_network.py`):**
   - Converts text into a 5,000-dimensional binary sparse representation via `HashingVectorizer(n_features=5000, stop_words="english", binary=True)`.
   - Architecture (`DeepNeuralNetwork`): Input projection (`5000 -> 4096`) + `LayerNorm` + `ReLU` + `Dropout(0.2)`, followed by **8 residual blocks** (`num_layers=10` total, each with `Linear -> LayerNorm -> ReLU -> Dropout -> Linear -> LayerNorm` + skip connection), ending in a `4096 -> 1` regression head.
   - Loads pre-trained weights from `deep_neural_network.pth` (auto-selecting `cuda`, `mps`, or `cpu`) and inverts standardized log-price predictions via $\exp(\hat{y} \cdot \sigma + \mu) - 1$ (`Y_MEAN = 4.4349`, `Y_STD = 1.0329`).

### 4. Agentic Orchestration & Memory (`deal_agent_framework.py`, `agents/planning_agent.py`, `agents/autonomous_planning_agent.py`)
- **`PlanningAgent`:** Coordinates scanning, pricing up to 5 candidate deals, ranking by `discount = estimate - deal.price`, triggering a Pushover alert if `discount > $50`, and persisting surfaced opportunities to `memory.json`.
- **`AutonomousPlanningAgent`:** Implements an autonomous tool-use loop with `gpt-5.1` and JSON tool schemas (`scan_the_internet_for_bargains`, `estimate_true_value`, `notify_user_of_deal`), letting the LLM drive multi-step tool execution until completion.
- **`DealAgentFramework`:** Manages persistent state (`products_vectorstore`, `memory.json`), lazy agent initialization, memory reset utilities, and 3D `TSNE` dimensionality reduction for vector space visualization.

### 5. Real-Time Alerts & Gradio Web Dashboard (`agents/messaging_agent.py`, `price_is_right.py`, `log_utils.py`)
- **`MessagingAgent`:** Integrates with the **Pushover API** (`sound="cashregister"`) for instant mobile deal alerts, and includes an LLM-crafted notification copy generator (`craft_message` using `openai/gpt-4o-mini` via LiteLLM).
- **Gradio 5 UI (`price_is_right.py`):**
  - **Deals Table:** Displays discovered bargains (`Deals found so far`, `Price`, `Estimate`, `Discount`, `URL`). Clicking any row triggers an on-demand Pushover notification.
  - **Live Agent Log Stream:** Uses a background worker thread, `queue.Queue`, and `log_utils.reformat` to convert ANSI agent color codes into a live auto-scrolling HTML terminal panel.
  - **3D Vector Store Explorer:** Interactive Plotly `Scatter3d` plot of 800 sampled ChromaDB product embeddings reduced via 3D t-SNE and color-coded across all 8 product categories.
  - **Autonomous Polling:** `gr.Timer(value=300, active=True)` automatically re-runs the deal-hunting pipeline every 5 minutes.

---

## Evaluation Harness & Discovered Deals (`agents/evaluator.py`, `memory.json`)

### Quantitative Evaluation Framework (`agents/evaluator.py`)
The `Tester` class provides a reusable, multi-threaded (`ThreadPoolExecutor`, 5 workers) evaluation suite across held-out test items (`DEFAULT_SIZE = 200`):
- **Metrics:** Mean Absolute Error (MAE in `$`), Mean Squared Error (MSE), and $R^2$ score.
- **Error-Trend Diagnostics:** Plots cumulative running mean absolute error with a shaded 95% confidence interval band (`± 1.96 * SD / sqrt(n)`).
- **Parity Scatter Plot:** Interactive Plotly `Actual Price` vs. `Predicted Price` chart against the $y = x$ reference line, color-coded by error tier (`green` for `< $40` or `< 20%`, `orange` for `< $80` or `< 40%`, `red` otherwise).

### Sample Discovered Deals (`memory.json`)
Real opportunities captured by the framework include:
- **Samsung Galaxy Watch Ultra (47mm LTE Titanium):** Listed at **\$350.00** vs. Estimated **\$773.81** (**\$423.81** discount)
- **TCL P2A Pro 27" QHD 320Hz Mini-LED Gaming Monitor:** Listed at **\$219.00** vs. Estimated **\$525.27** (**\$306.27** discount)
- **Refurbished Unlocked Apple iPhone 14 Pro Max (256GB):** Listed at **\$705.00** vs. Estimated **\$930.88** (**\$225.88** discount)
- **HP OmniBook 3 14" OLED Laptop (Snapdragon X, 16GB/256GB):** Listed at **\$459.00** vs. Estimated **\$682.02** (**\$223.02** discount)
- **Audio-Technica AT-LP60XBT Bluetooth Turntable:** Listed at **\$139.00** vs. Estimated **\$244.38** (**\$105.38** discount)

---

## Project Structure

```text
project_folder/
├── price_is_right.py              # Gradio 5 web UI, live log streaming, 3D t-SNE plot, 5-min timer
├── deal_agent_framework.py        # Core orchestrator, ChromaDB & memory.json persistence, t-SNE prep
├── pricer_service2.py             # Production Modal @app.cls service (4-bit QLoRA Llama-3.2-3B + cache)
├── pricer_service.py              # Earlier Modal function-based deployment
├── pricer_ephemeral.py            # Ephemeral Modal runner for interactive testing
├── llama.py                       # Base Llama-3.2-3B Modal connectivity test
├── hello.py                       # Modal region & remote execution smoke test
├── log_utils.py                   # ANSI-to-HTML color formatter for Gradio log console
├── memory.json                    # Persisted Opportunity records (prevents duplicate deal alerts)
├── deep_neural_network.pth        # Pre-trained weights for the 10-layer residual PyTorch model
├── products_vectorstore/          # Persistent ChromaDB store (20,000 embedded Amazon products)
├── pyproject.toml / uv.lock       # Python 3.12+ dependencies managed via uv
├── Tasks_1.ipynb – Tasks_5.ipynb  # Progressive development & validation notebooks
├── fine_tuning_train.ipynb        # Link to Google Colab QLoRA fine-tuning workflow
└── agents/
    ├── agent.py                   # Base Agent class with colored logging
    ├── deals.py                   # DealNews RSS scraper & Pydantic Deal/Opportunity schemas
    ├── scanner_agent.py           # gpt-5-mini Structured Outputs deal selector
    ├── preprocessor.py            # LiteLLM text normalizer (Ollama / Groq)
    ├── specialist_agent.py        # Modal RPC client for fine-tuned Llama-3.2-3B
    ├── frontier_agent.py          # MiniLM + ChromaDB RAG + gpt-5.1 estimator
    ├── neural_network_agent.py    # Wrapper for PyTorch DeepNeuralNetworkInference
    ├── deep_neural_network.py     # ResidualBlock, DeepNeuralNetwork & inference pipeline
    ├── ensemble_agent.py          # Weighted ensemble combiner (0.8 / 0.1 / 0.1)
    ├── planning_agent.py          # Deterministic deal-hunting workflow orchestrator
    ├── autonomous_planning_agent.py # OpenAI tool-calling autonomous agent loop
    ├── messaging_agent.py         # Pushover push notifications + gpt-4o-mini message copy
    ├── items.py                   # Hugging Face dataset schema & Hub helpers
    └── evaluator.py               # Parallel evaluation harness & Plotly diagnostic charts
```

---

## Setup & Running Locally

### Prerequisites
- Python `>= 3.11` (developed on `3.12.12` with `uv`)
- [Modal](https://modal.com) account & CLI configured (`huggingface-secret` configured in Modal Secrets)
- [Ollama](https://ollama.com) running locally with `llama3.2` pulled (or set `PRICER_PREPROCESSOR_MODEL` to a cloud model such as `groq/openai/gpt-oss-20b`)
- `deep_neural_network.pth` and `products_vectorstore/` present in `project_folder/` (generated via `Tasks_2.ipynb`)

### 1. Configure Environment Variables
Create a `.env` file in `project_folder/`:
```env
OPENAI_API_KEY=your_openai_api_key
HF_TOKEN=your_huggingface_token
PUSHOVER_USER=your_pushover_user_key
PUSHOVER_TOKEN=your_pushover_app_token
# Optional: override local Ollama preprocessor
# PRICER_PREPROCESSOR_MODEL=groq/openai/gpt-oss-20b
```

### 2. Install Dependencies
```bash
cd project_folder
uv sync
```

### 3. Deploy the Fine-Tuned Specialist Service on Modal
```bash
uv run modal deploy -m pricer_service2
```

### 4. Launch the Application
Run the full Gradio dashboard (auto-opens in browser and polls every 5 minutes):
```bash
uv run price_is_right.py
```
Or run a single headless agent pass from the CLI:
```bash
uv run deal_agent_framework.py
```

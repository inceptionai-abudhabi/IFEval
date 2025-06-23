# IFEval
# 🧠 Arabic IFEval – Instruction-Based Evaluation in Arabic

This repository provides an **Arabic adaptation** of [Google’s IFEval benchmark](https://huggingface.co/datasets/google/IFEval), designed to evaluate the **instruction-following capabilities** of large language models in **Arabic**. It extends the original IFEval framework with culturally and linguistically relevant instruction types and automated evaluation logic.

**IFEval** is the **first publicly available benchmark dataset** for assessing Arabic Large Language Models (LLMs) on their ability to **follow instructions**. It combines high-quality, manually verified prompts with a comprehensive suite of automated evaluation tools.

---

## 🔧 Key Features

- **📝 Arabic Instruction Templates**  
  Localized and adapted instructions to suit Arabic grammar, vocabulary, and formatting.

- **📏 Deterministic, Fair Evaluation**  
  Evaluation is carried out entirely through deterministic Python functions — no LLMs are used as judges. This ensures:
  - Equal, unbiased scoring across models.
  - Reproducibility of results if stochastic decoding parameters (e.g., temperature, top-p) are set to produce deterministic outputs.

- **📊 Benchmark Integration**  
  This evaluation framework powers the **Instruction Following** benchmark featured in the [Arabic Leaderboards](https://huggingface.co/spaces/inceptionai/Arabic-Leaderboards).  
  It is used to assess model performance on the `arabic_ifeval` dataset, as shown under the **Instruction Following** tab.

---
##  📦 Dataset
🧠 **Arabic_IFEval** covers **404 high-quality, human-curated prompts**, each combining linguistic, formatting, and syntactic constraints. 

You can find the benchmark data on 🤗 Hugging Face: [inceptionai/Arabic_IFEval](https://huggingface.co/datasets/inceptionai/Arabic_IFEval)

---

## 🗂️ Repository Layout

```bash
.
├── Evaluation.py              # Main evaluation pipeline
├── instruction_registry.py    # Registry mapping instruction types to logic classes
├── instructions.py            # All instruction classes implementing evaluation logic
├── instructions_util.py       # Utility functions (e.g., sentence splitting, word count)
├── requirements.txt           # List of Python dependencies
├── outputs/                   # Output directory for evaluation results
```

---
## ⚡ Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/inceptionai-abudhabi/IFEval.git
cd ifeval
```

### 2. Set up Python environment
Create and activate a Python environment (using Conda as an example):
```bash
conda create -n ifeval python=3.9 -y
conda activate ifeval
pip install -r requirements.txt
```

### 3. Load the IFEval dataset and run inference
Use the Hugging Face dataset loader to access prompts and generate model outputs:

```python
from datasets import load_dataset
import json

dataset = load_dataset("inceptionai/Arabic_IFEval", split="test")

# Replace this with your actual model inference
def run_model(prompt): 
    return "YOUR_MODEL_OUTPUT"

with open("model_outputs.jsonl", "w", encoding="utf-8") as f:
    for example in dataset:
        prompt = example["prompt"]
        response = run_model(prompt)
        json.dump({"prompt": prompt, "response": response}, f, ensure_ascii=False)
        f.write("\n")
```

### 4. Run the evaluation script
```bash
python3 Evaluation.py \
    --input_data=path/to/main_input_ifeval_data.jsonl \
    --input_response_data=path/to/model_outputs.jsonl \
    --output_dir=./outputs
```

### 5. View the results
The output directory (specified via `--output_dir`) will contain multiple result files:

- **`eval_results_strict_with_lang.jsonl`** → Strict evaluation: response must fully satisfy all instructions (e.g., length, format, punctuation)
- **`eval_results_loose_with_lang.jsonl`** → Loose evaluation: allows partial credit for responses that somewhat follow the instruction
- **`eval_results_language_check.jsonl`** → Pass/fail check for language constraints (e.g., Arabic-only)

The terminal will print overall accuracies (language, strict). These scores are used in the Arabic IFEval benchmark leaderboard: https://huggingface.co/spaces/inceptionai/Arabic-Leaderboards

## 📝 Notes
- The evaluation is fully deterministic (no LLM judge used)
- Scores are reproducible as long as model generations are deterministic (e.g., use `temperature=0`, `top_p=1.0`)
- This code powers the instruction-following benchmark at: https://huggingface.co/spaces/inceptionai/Arabic-Leaderboards (see "Instruction Following" tab)

---
## ⚡ Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/inceptionai-abudhabi/IFEval.git
cd ifeval
```

### 2. Set up Python environment
Create and activate a Python environment (using Conda as an example):
```bash
conda create -n ifeval python=3.9 -y
conda activate ifeval
pip install -r requirements.txt
```

### 3. Load the IFEval dataset and run inference
Use the Hugging Face dataset loader to access prompts and generate model outputs:

```python
from datasets import load_dataset
import json

dataset = load_dataset("inceptionai/Arabic_IFEval", split="test")

# Replace this with your actual model inference
def run_model(prompt): 
    return "YOUR_MODEL_OUTPUT"

with open("model_outputs.jsonl", "w", encoding="utf-8") as f:
    for example in dataset:
        prompt = example["prompt"]
        response = run_model(prompt)
        json.dump({"prompt": prompt, "response": response}, f, ensure_ascii=False)
        f.write("\n")
```

### 4. Run the evaluation script
```bash
python3 Evaluation.py \
    --input_data=path/to/main_input_ifeval_data.jsonl \
    --input_response_data=path/to/model_outputs.jsonl \
    --output_dir=./outputs
```

### 5. View the results
The output directory (specified via `--output_dir`) will contain multiple result files:

- **`eval_results_strict_with_lang.jsonl`** → Strict evaluation: response must fully satisfy all instructions (e.g., length, format, punctuation)
- **`eval_results_loose_with_lang.jsonl`** → Loose evaluation: allows partial credit for responses that somewhat follow the instruction
- **`eval_results_language_check.jsonl`** → Pass/fail check for language constraints (e.g., Arabic-only)

The terminal will print overall accuracies (language, strict). These scores are used in the Arabic IFEval benchmark leaderboard: https://huggingface.co/spaces/inceptionai/Arabic-Leaderboards

## 📝 Notes
- The evaluation is fully deterministic (no LLM judge used)
- Scores are reproducible as long as model generations are deterministic (e.g., use `temperature=0`, `top_p=1.0`)
- This code powers the instruction-following benchmark at: https://huggingface.co/spaces/inceptionai/Arabic-Leaderboards (see "Instruction Following" tab)

---

📜 License

```bash
Copyright 2025 G42 General Trading LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

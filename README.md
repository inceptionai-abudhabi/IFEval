# IFEval
# 🧠 Arabic IFEval – Instruction-Based Evaluation in Arabic
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)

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
├── evaluation.py              # Main evaluation pipeline
├── instruction_registry.py    # Registry mapping instruction types to logic classes
├── instructions.py            # All instruction classes implementing evaluation logic
├── instructions_util.py       # Utility functions (e.g., sentence splitting, word count)
├── requirements.txt           # List of Python dependencies
├── outputs/                   # Output directory for evaluation results
```

---
## ⚡ Quick Start

### Clone the repository
```bash
git clone https://github.com/inceptionai-abudhabi/IFEval.git
cd ifeval
```

### Set up Python environment
Create and activate a Python environment (using Conda as an example):
```bash
conda create -n ifeval python=3.9 -y
conda activate ifeval
pip install -r requirements.txt
```


## Usage

### Basic Evaluation

```bash
python evaluation.py \
  --input_data=path/to/input_data.jsonl \
  --input_response_data=path/to/responses.jsonl \
  --output_dir=path/to/output/
```

### Input Data Format

**Input Data (input_data.jsonl):**
```json
{
  "key": 1,
  "instruction_id_list": ["keywords:existence", "length_constraints:number_words"],
  "prompt": "Write a response that includes the word 'example' and has at least 50 words.",
  "kwargs": [
    {"keywords": ["example"]},
    {"num_words": 50, "relation": "at least"}
  ],
  "lang": ["en"]
}
```

**Response Data (responses.jsonl):**
```json
{
  "prompt": "Write a response that includes the word 'example' and has at least 50 words.",
  "response": "This is an example response that demonstrates how to follow instructions properly..."
}
```

### Output Files

The evaluation generates three output files in the specified output directory:

1. **`eval_results_language_check.jsonl`** - Language validation results
2. **`eval_results_strict_with_lang.jsonl`** - Strict evaluation with language gating
3. **`eval_results_strict_no_lang.jsonl`** - Strict evaluation without language constraints

## 📝 Notes
- The evaluation is fully deterministic (no LLM-as-a-judge used)
- Scores are reproducible as long as model generations are deterministic (e.g., use `temperature=0`, `top_p=1.0`)
- This code powers the instruction-following benchmark at: https://huggingface.co/spaces/inceptionai/Arabic-Leaderboards (see "Instruction Following" tab)

---

## 📜 License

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
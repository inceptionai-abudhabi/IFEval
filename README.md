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

- **📊 Benchmark-Backed**  
  This evaluation framework is used in the **instruction-following benchmark** reported in the [Arabic Leaderboards](https://huggingface.co/spaces/inceptionai/Arabic-Leaderboards), under the **Instruction Following** tab for the `arabic_ifeval` dataset.

---
##  📦 Dataset
🧠 **Arabic_IFEval** covers **404 high-quality, human-curated prompts**, each combining linguistic, formatting, and syntactic constraints. 

You can find the benchmark data on 🤗 Hugging Face: [inceptionai/Arabic_IFEval](https://huggingface.co/datasets/inceptionai/Arabic_IFEval)

---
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







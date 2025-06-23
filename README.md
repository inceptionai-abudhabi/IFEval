# IFEval
# 🧠 Arabic IFEval – Instruction-Based Evaluation in Arabic

This repository provides an **Arabic adaptation** of [Google’s IFEval benchmark](https://huggingface.co/datasets/google/IFEval), created to evaluate the **instruction-following capabilities** of large language models in **Arabic**. It extends the original IFEval framework with culturally and linguistically relevant instruction types and automated evaluation logic.

**IFEval** is the **first publicly available benchmark dataset** designed to evaluate Arabic Large Language Models (LLMs) on their ability to **follow instructions in Arabic**. It combines high-quality manually verified prompts with an extensive suite of automated evaluation tools.

---

## 🔧 Key Features

- **📝 Arabic Instruction Templates**  
  Localized and adapted instructions to suit Arabic grammar, vocabulary, and formatting.


- **🆕 New Arabic-Specific Instruction Types**
  - Validate the presence and count of specific Arabic diacritics (e.g., Fatha, Damma, Shadda)
  - Enforces use of **Arabic-only** or **English-only** punctuation

---
##  📦 Dataset
🧠 **Arabic_IFEval** covers **404 high-quality, human-curated prompts**, each combining linguistic, formatting, and syntactic constraints. 

You can find the benchmark data on 🤗 Hugging Face: [inceptionai/Arabic_IFEval](https://huggingface.co/datasets/inceptionai/Arabic_IFEval)

---
---

## 📁 Repository Structure

```bash
.
├── Evaluation.py              # Main evaluation pipeline
├── instruction_registry.py    # Registry mapping instruction types to logic classes
├── instructions.py            # All instruction classes implementing evaluation logic
├── instructions_util.py       # Utility functions (e.g., sentence splitting, word count)
├── outputs/                   # Output directory for evaluation results
```


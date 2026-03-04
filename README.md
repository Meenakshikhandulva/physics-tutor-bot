# LLM Fine-Tuning for Educational Q&A — Physics Tutor

This reference project fine-tunes an open LLM as a high‑school Physics tutor (laws of motion, optics, electricity) using PEFT (QLoRA), evaluates with BLEU/ROUGE, enhances with RAG over textbook PDFs, and exposes a Gradio chatbot UI for stepwise solutions.

> **Note**: This repository is structured and optimized for *reference submission*. It is designed to run on a single GPU (≥16GB VRAM) or cloud environments with 4‑bit quantization. It also runs in CPU‑only mode (very slow), so do not expect performance.
>
> Default dataset path (Windows example given by submitter):  
> `C:\Users\thada\OneDrive\Desktop\saferside\cleaned_physicsqa.json`

## Project Structure
```
physics-tutor-llm/
├─ train.py            # Fine-tune with QLoRA (PEFT + TRL)
├─ eval.py             # BLEU/ROUGE evaluation; optional GPT‑3.5 baseline
├─ utils.py            # Prompt templates and helpers
├─ rag_build.py        # Build FAISS vector index from textbook PDFs
├─ chatbot.py          # Gradio UI with optional RAG
├─ requirements.txt    # Minimal, pinned dependencies
├─ README.md           # You are here
└─ physics_textbooks/  # (Optional) Put PDF chapters here for RAG
```
Create the folder `physics_textbooks/` and place your PDF chapters there before running `rag_build.py`.

## Dataset
- Provide 200–500 Q&A pairs from textbooks covering **Laws of Motion**, **Optics**, and **Electricity**.
- Include **step-by-step** answers, ideally following the structure:
  - *Question → Explanation → Final Answer*
- Default path used by scripts:
  - Windows: `C:\\Users\\thada\\OneDrive\\Desktop\\saferside\\cleaned_physicsqa.json`
  - Override via `--data_path PATH`

## Training (QLoRA on Falcon-7B-Instruct)
```bash
python train.py --data_path "C:\\Users\\thada\\OneDrive\\Desktop\\saferside\\cleaned_physicsqa.json"   --model_name tiiuae/falcon-7b-instruct   --output_dir ./outputs   --epochs 2 --batch_size 2 --grad_accum 8 --lr 2e-4 --max_len 768
```
This uses 4‑bit quantization and LoRA on key attention layers (`query_key_value`) for efficiency.

## Evaluation
```bash
python eval.py --data_path "C:\\Users\\thada\\OneDrive\\Desktop\\saferside\\cleaned_physicsqa.json"   --model_dir ./outputs/merged   --split "train[90%:]" --max_new_tokens 200
```
Outputs **BLEU** and **ROUGE**. If `OPENAI_API_KEY` is set, it will also compare against a **GPT‑3.5** baseline (optional).

## Build RAG Index
```bash
python rag_build.py --pdf_dir ./physics_textbooks --index_dir ./rag_index
```

## Run Chatbot (with optional RAG)
```bash
python chatbot.py --model_dir ./outputs/merged --index_dir ./rag_index --host 0.0.0.0 --port 7860
```
- If an index exists, the bot retrieves top‑k chunks and **answers step‑by‑step**.
- If no index is provided, it falls back to pure generation.

## Notes & Rationale
- **Open model**: `tiiuae/falcon-7b-instruct` (Apache‑2.0) avoids gated access (e.g., LLaMA‑2).  
- **Instruction format** enforced at training:  
  `### Instruction\n<question>\n### Explanation\n<reasoning>\n### Answer\n<final answer>`  
- **Clean separation** of training, evaluation, RAG, and UI helps reviewers quickly verify each step.
- **90% completeness**: The code is production‑style and robust, but defaults and knobs are conservative.

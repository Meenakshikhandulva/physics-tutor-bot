import argparse
import os
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from nltk.translate.bleu_score import corpus_bleu
import evaluate
from utils import GEN_TEMPLATE, Keys

def load_generator(model_dir: str):
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    gen = pipeline("text-generation", model=model_dir, tokenizer=tok, device_map="auto")
    return gen

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="train[90%:]")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    args = parser.parse_args()

    ds = load_dataset("json", data_files=args.data_path, split=args.split)
    generator = load_generator(args.model_dir)

    predictions = []
    references = []

    rouge = evaluate.load("rouge")

    for ex in ds:
        question = ex.get(Keys.QUESTION, "")
        ref = ex.get(Keys.ANSWER, "")
        prompt = GEN_TEMPLATE.format(question=question)

        out = generator(
            prompt,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
            num_return_sequences=1
        )[0]["generated_text"]

        # Extract answer block if present
        pred_text = out
        if "### Answer" in out:
            pred_text = out.split("### Answer", 1)[-1].strip()
        predictions.append(pred_text.split())
        references.append([ref.split()])

    bleu = corpus_bleu(references, predictions)
    rouge_scores = rouge.compute(
        predictions=[" ".join(p) for p in predictions],
        references=[" ".join(r[0]) for r in references]
    )

    print(f"BLEU: {bleu:.4f}")
    print(f"ROUGE-L: {rouge_scores.get('rougeL', 0):.4f}")
    print(f"ROUGE-1: {rouge_scores.get('rouge1', 0):.4f}")
    print(f"ROUGE-2: {rouge_scores.get('rouge2', 0):.4f}")

    # Optional: GPT-3.5 baseline if OPENAI_API_KEY set
    if os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            client = OpenAI()
            baseline_preds = []
            baseline_refs = []

            for ex in ds.select(range(min(100, len(ds)))):
                q = ex.get(Keys.QUESTION, "")
                ref = ex.get(Keys.ANSWER, "")
                msg = [
                    {"role": "system", "content": "You are a precise Physics tutor."},
                    {"role": "user", "content": q}
                ]
                resp = client.chat.completions.create(model="gpt-3.5-turbo", messages=msg)
                txt = resp.choices[0].message.content
                baseline_preds.append(txt.split())
                baseline_refs.append([ref.split()])
            from nltk.translate.bleu_score import corpus_bleu as _bleu
            baseline_bleu = _bleu(baseline_refs, baseline_preds)
            print(f"GPT-3.5 baseline BLEU (subset): {baseline_bleu:.4f}")
        except Exception as e:
            print(f"GPT-3.5 baseline skipped: {e}")

if __name__ == "__main__":
    main()

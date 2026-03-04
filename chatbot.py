import argparse
import os
import gradio as gr
from transformers import AutoTokenizer, pipeline
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

INSTRUCT = (
    "You are a Physics tutor. Use the retrieved context (if any) and answer step-by-step.\n"
    "Strictly format your response as:\n"
    "### Explanation\n"
    "- numbered steps\n"
    "### Answer\n"
    "final short answer"
)

def load_generator(model_dir: str):
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    gen = pipeline("text-generation", model=model_dir, tokenizer=tok, device_map='auto')
    return gen

def load_retriever(index_dir: str):
    if not index_dir or not os.path.isdir(index_dir):
        return None
    embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(index_dir, embeddings=embed, allow_dangerous_deserialization=True).as_retriever(search_kwargs={"k": 4})

def build_prompt(question: str, context: str = "") -> str:
    ctx_block = f"Context:\n{context}\n\n" if context else ""
    return f"{INSTRUCT}\n\n{ctx_block}Question: {question}\n"

def respond(question, history, generator, retriever, max_new_tokens=256):
    # Retrieve context
    ctx = ""
    if retriever is not None:
        docs = retriever.get_relevant_documents(question)
        ctx = "\n\n".join([d.page_content[:800] for d in docs])

    prompt = build_prompt(question, ctx)
    out = generator(prompt, max_new_tokens=max_new_tokens, do_sample=True, top_p=0.9, temperature=0.6)[0]["generated_text"]
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="./outputs/merged")
    parser.add_argument("--index_dir", type=str, default="./rag_index")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    generator = load_generator(args.model_dir)
    retriever = load_retriever(args.index_dir)

    with gr.Blocks() as demo:
        gr.Markdown("# 🧪 Physics Tutor — Stepwise Solutions")
        inp = gr.Textbox(label="Ask a Physics question")
        chat = gr.Chatbot()
        btn = gr.Button("Generate")
        state = gr.State([])

        def _on_click(q, s):
            ans = respond(q, s, generator, retriever)
            s = s + [(q, ans)]
            return "", s, s

        btn.click(_on_click, inputs=[inp, state], outputs=[inp, chat, state])

    demo.launch(server_name=args.host, server_port=args.port, show_api=False)

if __name__ == "__main__":
    main()

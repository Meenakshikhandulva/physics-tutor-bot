import argparse
import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf_dir", type=str, default="./physics_textbooks")
    parser.add_argument("--index_dir", type=str, default="./rag_index")
    parser.add_argument("--chunk_size", type=int, default=800)
    parser.add_argument("--chunk_overlap", type=int, default=120)
    args = parser.parse_args()

    os.makedirs(args.index_dir, exist_ok=True)

    print(f"Loading PDFs from: {args.pdf_dir}")
    loader = PyPDFDirectoryLoader(args.pdf_dir)
    docs = loader.load()

    print("Splitting documents...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    chunks = splitter.split_documents(docs)

    print("Embedding and building FAISS index...")
    embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vs = FAISS.from_documents(chunks, embed)

    print(f"Saving index to: {args.index_dir}")
    vs.save_local(args.index_dir)
    print("Done.")

if __name__ == "__main__":
    main()

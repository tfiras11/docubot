!pip install gradio PyPDF2 faiss-cpu sentence-transformers transformers

import gradio as gr
import faiss
import PyPDF2
import io
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

#  Load models 
embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-large")

#chunk text ----
def chunk_text(text, chunk_size=100, overlap=30):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks

#Build index from PDF
def build_index(pdf_file):
    with open(pdf_file.name, "rb") as f:
        pdf_data = io.BytesIO(f.read())
        reader = PyPDF2.PdfReader(pdf_data)

    texte = ""
    for page in reader.pages:
        texte += page.extract_text() + "\n"

    chunks = chunk_text(texte)
    index = faiss.IndexFlatL2(embedder.get_sentence_embedding_dimension())
    embeddings = embedder.encode(chunks)
    index.add(embeddings)
    return texte, chunks, index

#  Retrieval
def retrieve(query, index, chunks, k=3):
    query_emb = embedder.encode([query])
    D, I = index.search(np.array(query_emb), k)
    return [chunks[i] for i in I[0]]

# ---- QA function ----
def ask_docubot(pdf_file, query):
    if pdf_file is None:
        return "⚠️ Please upload a PDF first."
    if not query.strip():
        return "⚠️ Please enter a question."

    # Build index
    texte, chunks, index = build_index(pdf_file)

    # Retrieve context
    context = "\n".join(retrieve(query, index, chunks))

    # Generate answer
    prompt = f"Answer based only on this context:\n{context}\n\nQuestion: {query}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=200)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Gradio UI 
with gr.Blocks() as demo:
    gr.Markdown("# 📚 DocuBot - PDF Q&A Chatbot")

    pdf_file = gr.File(label="Upload your PDF", file_types=[".pdf"])
    query = gr.Textbox(label="Ask a question about your PDF:")
    answer = gr.Textbox(label="Answer")

    btn = gr.Button("Get Answer")
    btn.click(fn=ask_docubot, inputs=[pdf_file, query], outputs=answer)

#  Launch with shareable link
demo.launch(share=True)

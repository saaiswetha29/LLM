import os
import base64
import numpy as np 
from groq import Groq
from dotenv import load_dotenv
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import torch

st.set_page_config(
    page_title="Data Annotation Team Chatbot",
    page_icon="📄",
    layout="wide"
)
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY or GROQ_API_KEY.strip() == "":
    GROQ_API_KEY = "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"

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY environment variable is completely missing.")
    st.stop() 

groq_client = Groq(api_key=GROQ_API_KEY)   

@st.cache_resource
def get_accessible_groq_model(_client):
    try:
        model_list = _client.models.list()
        accessible_ids = [m.id for m in model_list.data]
        preferences = [
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ]
        for model in preferences:
            if model in accessible_ids:
                return model
        return accessible_ids[0] if accessible_ids else "llama-3.1-8b-instant"
    except Exception:
        return "llama-3.1-8b-instant"

GROQ_MODEL = get_accessible_groq_model(groq_client)

st.info(f"🤖 Active Model: {GROQ_MODEL} (Vision: qwen/qwen3.8-27b)")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

def extract_text_from_pdf(pdf_file):
    pdf_reader = PdfReader(pdf_file)
    extracted_pages = []

    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            extracted_pages.append(page_text)

    document_text = "\n".join(extracted_pages)
    return document_text, len(pdf_reader.pages)

def split_text_into_chunks(text, chunk_size=180, chunk_overlap=20):
    words = text.split()
    chunks = []
    step_size = chunk_size - chunk_overlap
    for start_index in range(0, len(words), step_size):
        end_index = start_index + chunk_size
        chunk_words = words[start_index:end_index]
        chunk_text = " ".join(chunk_words)
        if chunk_text.strip():
            chunks.append(chunk_text)
    return chunks 

def create_embeddings_for_chunks(chunks, model):
    embeddings = model.encode(chunks, convert_to_tensor=True, normalize_embeddings=True)
    return embeddings

def create_faiss_index(embeddings):
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.cpu().detach().numpy()
    elif not isinstance(embeddings, np.ndarray):
        embeddings = np.array(embeddings)

    embedding_dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(embedding_dimension)
    index.add(embeddings.astype("float32"))
    return index

def retrieve_relevant_chunks(question, model, index, chunks, top_k=3):
    question_embedding = model.encode(question, convert_to_numpy=True, normalize_embeddings=True)
    if isinstance(question_embedding, torch.Tensor):
        question_embedding = question_embedding.cpu().numpy()

    question_embedding_np = question_embedding.astype("float32").reshape(1, -1)
    scores, indices = index.search(question_embedding_np, top_k)

    relevant_chunks = []
    for chunk_index in indices[0]:
        if chunk_index != -1 and chunk_index < len(chunks):
            relevant_chunks.append(chunks[chunk_index])
    return relevant_chunks

def generate_answer(question, relevant_chunks, client, model_name):
    context = "\n\n".join(relevant_chunks)
    system_prompt = """
You are a document question-answering assistant.
Answer the user's question using only the context provided from the uploaded document.
If the answer is not available in the context, say:
"I could not find that information in the document."
Do not use outside knowledge.
Keep the answer clear and concise.
"""
    user_prompt = f"Document context:\n{context}\n\nQuestion:\n{question}"
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0
    )
    return response.choices[0].message.content
    
def generate_multimodal_pdf_answer(question, relevant_chunks, base64_image, client):
    vision_model = "qwen/qwen3.8-27b"
    context = "\n\n".join(relevant_chunks) if relevant_chunks else "No specific PDF text retrieved."

    system_prompt = """
You are an advanced AI assistant that analyzes both a provided PDF document context and an uploaded image.
Answer the user's question accurately by correlating the information inside the uploaded image with the background context extracted from the PDF.
If the answer cannot be found in the image or the PDF context, state clearly that the information is missing.
"""
    user_prompt = f"""
Background PDF Document Context:
{context}

User Question based on the pasted image and PDF:
{question}
"""
    response = client.chat.completions.create(
        model=vision_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]
            }
        ],
        temperature=0.2
    )
    return response.choices[0].message.content

st.title("📄 LLM Chatbot")
st.write("Upload your PDF below. In the chat box at the bottom, you can *paste your screenshots directly* along with your question!")

# --- PDF Upload in Main Screen ---
uploaded_file = st.file_uploader("Upload your PDF document", type=["pdf"])

# Session State Initialization for Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Process PDF if uploaded
faiss_index = None
document_chunks = None
page_count = 0

if uploaded_file is not None:
    document_text, page_count = extract_text_from_pdf(uploaded_file)
    if not document_text.strip():
        st.error("No text found in the PDF.")
    else:
        document_chunks = split_text_into_chunks(document_text)
        with st.spinner("Creating document embeddings..."):
            chunk_embeddings = create_embeddings_for_chunks(document_chunks, embedding_model)
            faiss_index = create_faiss_index(chunk_embeddings)
        st.success(f"PDF Uploaded Successfully: {uploaded_file.name} ({page_count} Pages)")
        
        with st.expander("Preview Extracted Text"):
            st.text_area("Document Text", document_text, height=150, disabled=True)

# Display existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "image" in message and message["image"] is not None:
            st.image(message["image"], caption="Pasted Screenshot", width=300)

# --- Chat Input with Direct File/Image Paste Support ---
st.markdown("---")


chat_input_val = st.chat_input("Type your question or paste your screenshot here...", accept_file=True, file_type=["jpg", "jpeg", "png"])

if chat_input_val:
    user_question = chat_input_val.text if hasattr(chat_input_val, "text") else str(chat_input_val)
    pasted_image = chat_input_val.files[0] if hasattr(chat_input_val, "files") and chat_input_val.files else None

    base64_img = None
    img_display = None
    if pasted_image is not None:
        img_bytes = pasted_image.getvalue()
        base64_img = base64.b64encode(img_bytes).decode("utf-8")
        img_display = pasted_image

    # Append user message and image to history and display it
    st.session_state.messages.append({"role": "user", "content": user_question, "image": img_display})
    
    with st.chat_message("user"):
        st.markdown(user_question)
        if img_display is not None:
            st.image(img_display, width=300)

    with st.chat_message("assistant"):
        with st.spinner("Thinking and analyzing PDF + Screenshot..."):
            answer = ""
            
            # Retrieve relevant PDF chunks based on user question
            relevant_chunks = []
            if faiss_index is not None and document_chunks is not None:
                relevant_chunks = retrieve_relevant_chunks(user_question, embedding_model, faiss_index, document_chunks, top_k=3)

            # Scenario A: User pasted an image alongside the question + PDF context
            if base64_img is not None:
                answer = generate_multimodal_pdf_answer(user_question, relevant_chunks, base64_img, groq_client)
            
            # Scenario B: Only PDF text RAG
            elif faiss_index is not None and document_chunks is not None:
                answer = generate_answer(user_question, relevant_chunks, groq_client, GROQ_MODEL)
            
            # Scenario C: Normal chat
            else:
                response = groq_client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[{"role": "user", "content": user_question}],
                    temperature=0.3
                )
                answer = response.choices[0].message.content

            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer, "image": None})
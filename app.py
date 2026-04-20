import streamlit as st
from rag_pipeline import load_and_process_pdf, create_vector_store, create_qa_chain
from utils import save_uploaded_file

st.set_page_config(page_title="Sustainability & Healthcare AI", layout="wide")

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "loaded_file_name" not in st.session_state:
    st.session_state.loaded_file_name = None

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Manrope:wght@400;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Manrope', sans-serif;
    }

    .hero {
        background: linear-gradient(130deg, #e4f6ec 0%, #d8f3e8 50%, #f3fbf7 100%);
        border: 1px solid #cde8d9;
        border-radius: 20px;
        padding: 1.1rem 1.2rem;
        margin-bottom: 1rem;
    }

    .title {
        font-family: 'Playfair Display', serif;
        margin: 0 0 0.2rem 0;
        color: #1d4b39;
        font-size: 1.9rem;
    }

    .subtitle {
        margin: 0;
        color: #2b5b49;
        font-size: 0.98rem;
    }

    .card {
        background: #ffffff;
        border: 1px solid #dfeae4;
        border-radius: 16px;
        padding: 0.9rem 1rem 1rem;
    }

    .eco-badge {
        display: inline-block;
        font-size: 0.82rem;
        color: #0f6a42;
        background: #e9fbf1;
        border: 1px solid #bcebcf;
        border-radius: 999px;
        padding: 0.18rem 0.62rem;
        margin-right: 0.35rem;
        margin-bottom: 0.4rem;
    }

    .chat-shell {
        border: 1px solid #dfeae4;
        border-radius: 18px;
        background: linear-gradient(180deg, #fbfefc 0%, #f4faf6 100%);
        padding: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1 class="title">Sustainable Insight Chatbot 🌍</h1>
        <p class="subtitle">
            Upload a document, ask questions, and get AI responses focused on sustainability and healthcare impact.
        </p>
        <span class="eco-badge">♻️ ESG</span>
        <span class="eco-badge">🌱 Sustainable</span>
        <span class="eco-badge">🍃 Climate-Aware</span>
    </div>
    """,
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1, 2])

with left_col:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("### 📄 Upload Document")
    uploaded_file = st.file_uploader("Choose PDF", type="pdf")

    if st.button("Index Document", use_container_width=True):
        if uploaded_file is None:
            st.warning("Please upload a PDF before indexing.")
        else:
            pdf_path = save_uploaded_file(uploaded_file)
            with st.spinner("Building knowledge base from your document..."):
                chunks = load_and_process_pdf(pdf_path)
                db = create_vector_store(chunks)
                st.session_state.qa_chain = create_qa_chain(db)
                st.session_state.loaded_file_name = uploaded_file.name
                st.session_state.chat_history = []
            st.success("Document indexed. You can start chatting now.")

    if st.session_state.loaded_file_name:
        st.markdown(
            f"<span class='eco-badge'>✅ Active File: {st.session_state.loaded_file_name}</span>",
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown("<div class='chat-shell'>", unsafe_allow_html=True)
    st.markdown("### 💬 Chat")

    if not st.session_state.chat_history:
        st.info("Start by uploading and indexing a document, then ask your first question.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    prompt = st.chat_input("Ask about sustainability, ESG, healthcare, or ECG details")
    if prompt:
        if st.session_state.qa_chain is None:
            st.warning("Upload and index a document first.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Generating sustainable insights..."):
                    answer = st.session_state.qa_chain.run(prompt)
                st.write(answer)

            st.session_state.chat_history.append({"role": "assistant", "content": answer})

    st.markdown("</div>", unsafe_allow_html=True)

st.sidebar.title("🌿 Quick Prompts")
st.sidebar.write("- What are the top sustainability KPIs in this report?")
st.sidebar.write("- Summarize healthcare outcomes and ESG implications.")
st.sidebar.write("- Identify environmental risks and recommended actions.")
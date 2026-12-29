
import streamlit as st
import pandas as pd

from src.document_processor import extract_text_from_pdf
from src.chunking import create_chunks
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.generator import AnswerGenerator
from src.retrieval_benchmark import run_benchmark, DEFAULT_DATASET
from src.evaluation.answer_evaluator import AnswerEvaluator


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #10111D;
    color: #F4F1FF;
}

[data-testid="stChatInput"] textarea {
    color: #000000 !important;
    background-color: #FFFFFF !important;
    caret-color: #000000 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #666666 !important;
    opacity: 1;
}

[data-testid="stSidebar"] {
    background: #171725;
    border-right: 1px solid #302B45;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] strong,
[data-testid="stChatMessage"] span {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

[data-testid="stChatMessage"] ul {
    color: #FFFFFF !important;
}

[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3 {
    color: #FFFFFF !important;
}

[data-testid="stChatMessage"] a {
    color: #B69AFF !important;
}

h1, h2, h3 {
    color: #F4F1FF !important;
}

p, label, span {
    color: #C5C0D5;
}

.metric-card {
    background: #222236;
    border: 1px solid #37314F;
    padding: 22px;
    border-radius: 15px;
    margin-bottom: 12px;
}

.metric-title {
    color: #AAA3BF;
    font-size: 14px;
}

.metric-value {
    color: #B69AFF;
    font-size: 30px;
    font-weight: 700;
}

.section-card {
    background: #1B1B2C;
    border: 1px solid #37314F;
    padding: 20px;
    border-radius: 15px;
}

.stButton > button {
    background: #7957E8;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 9px 20px;
}

.stButton > button:hover {
    background: #9476F2;
    color: white;
}

[data-testid="stFileUploader"] {
    background: #1B1B2C;
    border: 1px dashed #7957E8;
    border-radius: 12px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- INITIALIZE BACKEND ----------------

@st.cache_resource
def initialize_system():

    generator = EmbeddingGenerator()
    store = VectorStore()

    retriever = Retriever(
        embedding_generator=generator,
        vector_store=store
    )

    answer_generator = AnswerGenerator()
    answer_evaluator = AnswerEvaluator()

    return (
        generator,
        store,
        retriever,
        answer_generator,
        answer_evaluator
    )


(
    generator,
    store,
    retriever,
    answer_generator,
    answer_evaluator
) = initialize_system() 

# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_documents" not in st.session_state:
    st.session_state.uploaded_documents = []

if "benchmark_results" not in st.session_state:
    st.session_state.benchmark_results = None


# ---------------- HELPER FUNCTIONS ----------------

def render_metric_card(title, value):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def render_rag_evaluation(evaluation):

    st.markdown("### RAG Answer Quality Evaluation")

    faithfulness = evaluation["faithfulness"]
    answer_relevance = evaluation["answer_relevance"]
    context_relevance = evaluation["context_relevance"]

    results = [
        ("Faithfulness", faithfulness),
        ("Answer Relevance", answer_relevance),
        ("Context Relevance", context_relevance)
    ]

    valid_scores = [
        result["score"]
        for _, result in results
        if result["score"] is not None
    ]

    col1, col2, col3 = st.columns(3)

    columns = [col1, col2, col3]

    for column, (name, result) in zip(columns, results):

        score = result["score"]

        with column:

            if score is not None:

                st.metric(
                    name,
                    f"{score:.2f} / 1.00"
                )

                st.progress(score)

            else:

                st.metric(name, "Unavailable")

            st.caption(result["reason"])

    if valid_scores:

        overall_score = sum(valid_scores) / len(valid_scores)

        st.metric(
            "Overall RAG Quality Score",
            f"{overall_score:.2f} / 1.00"
        )

        if len(valid_scores) < 3:
            st.warning(
                "Overall score is based only on successful evaluations."
            )
    else:

        st.warning(
            "Overall score unavailable because all evaluations failed."
        )



def render_query_details(results, k_label):

    st.markdown(f"### Query-wise Results — {k_label}")

    for index, result in enumerate(results, start=1):

        relevant_ids = set(result["relevant_ids"])
        retrieved_ids = result["retrieved_ids"]

        with st.expander(
            f"Query {index}: {result['question']}"
        ):

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Precision@K",
                f"{result['precision_at_k']:.4f}"
            )

            col2.metric(
                "Recall@K",
                f"{result['recall_at_k']:.4f}"
            )

            col3.metric(
                "Reciprocal Rank",
                f"{result['reciprocal_rank']:.4f}"
            )

            st.markdown("**Retrieved Chunks**")

            for rank, chunk_id in enumerate(
                retrieved_ids,
                start=1
            ):

                if chunk_id in relevant_ids:
                    st.success(
                        f"Rank {rank} — {chunk_id} ✓ Relevant"
                    )
                else:
                    st.write(
                        f"Rank {rank} — {chunk_id} — Not relevant"
                    )

            st.markdown("**Expected Relevant Chunks**")

            for chunk_id in relevant_ids:
                st.write(f"• {chunk_id}")


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# 🧠 DocuMind AI")
    st.caption("ENTERPRISE KNOWLEDGE INTELLIGENCE")

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Documents",
            "AI Chat",
            "Benchmarks"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### System Status")
    st.success("AI Engine Ready")
    st.caption("Powered by Retrieval-Augmented Generation")


# ---------------- HEADER ----------------

st.markdown(
    "<h1>DocuMind AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "Enterprise Knowledge Intelligence Platform"
)

st.divider()


# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.subheader("Dashboard Overview")

    total_documents = len(
        st.session_state.uploaded_documents
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        render_metric_card(
            "Total Documents",
            total_documents
        )

    with col2:
        render_metric_card(
            "Questions Asked",
            len(st.session_state.messages) // 2
        )

    with col3:
        render_metric_card(
            "AI Engine",
            "Ready"
        )

    st.markdown("### Welcome to your knowledge workspace")

    st.markdown("""
    <div class="section-card">
        Upload your PDF documents, ask questions in natural language,
        and evaluate retrieval performance using built-in benchmarks.
    </div>
    """, unsafe_allow_html=True)


# ---------------- DOCUMENTS ----------------

elif page == "Documents":

    st.subheader("Document Management")

    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents"):

        if uploaded_files:

            progress = st.progress(0)

            for index, uploaded_file in enumerate(uploaded_files):

                document_id = uploaded_file.name.replace(
                    " ", "_"
                )

                try:

                    pages = extract_text_from_pdf(
                        uploaded_file
                    )

                    chunks = create_chunks(pages)

                    embeddings = generator.generate_embeddings(
                        [chunk["text"] for chunk in chunks]
                    )

                    store.add_documents(
                        chunks,
                        embeddings,
                        document_id=document_id,
                        filename=uploaded_file.name
                    )

                    if uploaded_file.name not in st.session_state.uploaded_documents:

                        st.session_state.uploaded_documents.append(
                            uploaded_file.name
                        )

                    st.success(
                        f"Successfully processed: {uploaded_file.name}"
                    )

                    # New documents may change benchmark results.
                    st.session_state.benchmark_results = None

                except Exception as error:

                    st.error(
                        f"Error processing {uploaded_file.name}: {error}"
                    )

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

        else:
            st.warning("Please upload at least one PDF.")

    st.markdown("### Uploaded Documents")

    if st.session_state.uploaded_documents:

        for filename in st.session_state.uploaded_documents:

            st.markdown(
                f"📄 **{filename}** — Processed"
            )

    else:
        st.info("No documents uploaded yet.")


# ---------------- AI CHAT ----------------

elif page == "AI Chat":

    st.subheader("AI Knowledge Assistant")

    st.caption(
        "Ask questions about your uploaded documents."
    )

    # Display previous chat messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                evaluation = message.get("evaluation")

                if evaluation:

                    with st.expander(
                        "View RAG Answer Quality Evaluation"
                    ):
                        render_rag_evaluation(evaluation)

    # Chat input
    question = st.chat_input(
        "Ask something about your documents..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Searching your knowledge base..."
                ):

                    retrieved_results = retriever.retrieve(
                        question
                    )

                    answer = answer_generator.generate_answer(
                        question,
                        retrieved_results
                    )

                st.markdown(answer)

                with st.spinner("Evaluating answer quality..."):

                    faithfulness_result = (
                        answer_evaluator.evaluate_faithfulness(
                            answer=answer,
                            context=retrieved_results
                        )
                    )

                    answer_relevance_result = (
                        answer_evaluator.evaluate_answer_relevance(
                            question=question,
                            answer=answer
                        )
                    )

                    context_relevance_result = (
                        answer_evaluator.evaluate_context_relevance(
                            question=question,
                            context=retrieved_results
                        )
                    )

                evaluation = {
                    "faithfulness": faithfulness_result,
                    "answer_relevance": answer_relevance_result,
                    "context_relevance": context_relevance_result
                }

                with st.expander(
                    "View RAG Answer Quality Evaluation",
                    expanded=True
                ):

                    render_rag_evaluation(evaluation)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "evaluation": evaluation
                })

            except Exception as error:

                st.error(
                    f"Unable to generate answer: {error}"
                )

# ---------------- BENCHMARKS ----------------

elif page == "Benchmarks":

    st.subheader("Retrieval Analytics")

    st.markdown("""
    <div class="section-card">
        Evaluate retrieval quality using Precision@K,
        Recall@K, Mean Reciprocal Rank (MRR), and Hit Rate@K.
        Compare retrieval performance at K=3 and K=5.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Benchmark Configuration")

    col1, col2 = st.columns(2)

    col1.metric("Benchmark Dataset", "7 Queries")
    col2.metric("Evaluation Modes", "K = 3 and K = 5")

    st.caption(
        f"Dataset: {DEFAULT_DATASET}"
    )

    if st.button(
        "🚀 Run Retrieval Benchmark",
        use_container_width=True
    ):

        try:

            if not DEFAULT_DATASET.exists():

                st.error(
                    f"Benchmark dataset not found: {DEFAULT_DATASET}"
                )
                st.stop()

            if store.collection.count() == 0:

                st.warning(
                    "No documents found in the vector database. "
                    "Please process the benchmark document first."
                )
                st.stop()

            with st.spinner(
                "Running K=3 and K=5 retrieval evaluations..."
            ):

                summary_k3, results_k3 = run_benchmark(
                    retriever,
                    dataset_path=DEFAULT_DATASET,
                    top_k=3,
                    document_id="Dipti_Khadgi_Resume.pdf"
                )

                summary_k5, results_k5 = run_benchmark(
                    retriever,
                    dataset_path=DEFAULT_DATASET,
                    top_k=5,
                    document_id="Dipti_Khadgi_Resume.pdf"
                )

                st.session_state.benchmark_results = {
                    "k3": summary_k3,
                    "k5": summary_k5,
                    "results_k3": results_k3,
                    "results_k5": results_k5
                }

            st.success(
                "Benchmark evaluation completed successfully!"
            )

        except Exception as error:

            st.error(
                f"Benchmark execution failed: {error}"
            )
    # ---------------- DISPLAY RESULTS ----------------

benchmark = st.session_state.benchmark_results

if benchmark:

        summary_k3 = benchmark["k3"]
        summary_k5 = benchmark["k5"]

        st.divider()

        st.markdown("## Overall Retrieval Performance")

        selected_k = st.selectbox(
            "Select K for detailed metrics",
            [3, 5],
            key="benchmark_selected_k"
        )

        selected_summary = (
            summary_k3 if selected_k == 3 else summary_k5
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Precision@K",
            f"{selected_summary['precision_at_k']:.4f}"
        )

        col2.metric(
            "Recall@K",
            f"{selected_summary['recall_at_k']:.4f}"
        )

        col3.metric(
            "MRR",
            f"{selected_summary['mrr']:.4f}"
        )

        col4.metric(
            "Hit Rate@K",
            f"{selected_summary['hit_rate_at_k']:.4f}"
        )

        st.caption(
            f"Results calculated using {selected_summary['total_queries']} benchmark queries."
        )

        # ---------------- K COMPARISON ----------------

        st.divider()

        st.markdown("## K=3 vs K=5 Comparison")

        comparison_data = pd.DataFrame({
            "Metric": [
                "Precision@K",
                "Recall@K",
                "MRR",
                "Hit Rate@K"
            ],
            "K=3": [
                summary_k3["precision_at_k"],
                summary_k3["recall_at_k"],
                summary_k3["mrr"],
                summary_k3["hit_rate_at_k"]
            ],
            "K=5": [
                summary_k5["precision_at_k"],
                summary_k5["recall_at_k"],
                summary_k5["mrr"],
                summary_k5["hit_rate_at_k"]
            ]
        })

        st.dataframe(
            comparison_data.style.format({
                "K=3": "{:.4f}",
                "K=5": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Performance Comparison Chart")

        chart_data = comparison_data.set_index("Metric")

        st.bar_chart(chart_data)

        # ---------------- QUERY DETAILS ----------------

        st.divider()

        st.markdown("## Detailed Query Analysis")

        detail_tab1, detail_tab2 = st.tabs([
            "K = 3 Results",
            "K = 5 Results"
        ])

        with detail_tab1:

            render_query_details(
                benchmark["results_k3"],
                "K = 3"
            )

        with detail_tab2:

            render_query_details(
                benchmark["results_k5"],
                "K = 5"
            )

else:

    st.info(
        "Click 'Run Retrieval Benchmark' to calculate "
        "actual retrieval performance."
    )

    if st.button(
    "🚀 Run Retrieval Benchmark",
    use_container_width=True,
    key="run_retrieval_benchmark"
):

        st.rerun()

    st.markdown("### Available Evaluation Metrics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Precision@K", "—")
    col2.metric("Recall@K", "—")
    col3.metric("MRR", "—")
    col4.metric("Hit Rate@K", "—")
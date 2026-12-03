"""
Question Analyzer Web Application
Flow: Step 1 (OCR Extract) → Step 2 (Train Model) → Step 3 (Analyze & Results)
"""

import os

# Must be set BEFORE importing transformers to prevent it from loading TensorFlow.
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import re
import io
import tempfile
import streamlit as st
import pandas as pd
from pathlib import Path

import sys
from pathlib import Path

# Add the repository root to Python's import path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from app.pipeline import QuestionAnalysisPipeline


# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Question Analyzer",
    page_icon="📚",
    layout="wide"
)

# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────
defaults = {
    "pipeline": None,
    "pipeline_error": None,
    "model_trained": False,
    # Step 1 outputs
    "exercise_df": None,   # DataFrame: exercise_id | question_text | chapter_name
    "paper_df": None,      # DataFrame: question_id | question_text
    "chapter_map": {},     # {1: "Chapter Name", 2: "Chapter Name", ...}
    # Step 3 output
    "analysis_results": None,
    "evaluation_results": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Initialize pipeline once
MODEL_DIR = os.environ.get("QUESTION_ANALYZER_MODEL_DIR", "data/models/bert_model")
if st.session_state.pipeline is None and st.session_state.pipeline_error is None:
    try:
        st.session_state.pipeline = QuestionAnalysisPipeline()
    except Exception as e:
        st.session_state.pipeline_error = str(e)

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
st.sidebar.title("📚 Question Analyzer")
st.sidebar.caption("OCR + BERT Chapter Classification")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📄 Step 1: OCR Extraction",
        "🧠 Step 2: Train Model",
        "📊 Step 3: Analyze & Results",
        # "🎯 Step 4: Model Accuracy",
    ],
)

# Pipeline status in sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔄 Pipeline Status")
s1 = "✅" if st.session_state.exercise_df is not None or st.session_state.paper_df is not None else "⏳"
s2 = "✅" if st.session_state.model_trained else "⏳"
s3 = "✅" if st.session_state.analysis_results is not None else "⏳"
s4 = "✅" if st.session_state.evaluation_results is not None else "⏳"
st.sidebar.markdown(f"{s1} Step 1: OCR Extraction")
st.sidebar.markdown(f"{s2} Step 2: Model Trained")
st.sidebar.markdown(f"{s3} Step 3: Results Ready")
# st.sidebar.markdown(f"{s4} Step 4: Accuracy Checked")


# ─────────────────────────────────────────────
# Helper: parse chapter index from raw OCR text
# ─────────────────────────────────────────────
def parse_chapter_index(index_text: str) -> dict:
    """
    Extract {chapter_number: chapter_name} from OCR'd index/ToC text.
    Handles patterns like:
      - "Chapter 1: Getting Started"
      - "Unit 1 - Getting Started"
      - "1. Getting Started"
      - "1  Getting Started"
    """
    def clean_title(value: str) -> str:
        value = re.sub(r'\.{2,}.*$', '', value)
        value = re.sub(r'\s+\d+\s*$', '', value)
        value = re.sub(r'\s+', ' ', value).strip(" .:-–—")
        return value

    def is_chapter_title(value: str) -> bool:
        if not value:
            return False
        lower = value.lower()
        if lower in {
            "contents", "table of contents", "preface", 
            "index", "glossary", "appendix", "acknowledgments",
            "bibliography", "references"
        }:
            return False
        if lower.startswith(("part ", "section ", "chapter summary", "defined terms")):
            return False
        if re.match(r'^\d+(?:\.\d+)*$', value):
            return False
        if re.match(r'^[ivxlcdm]+$', lower):
            return False
        return bool(re.search(r'[A-Za-z]', value))

    chapter_map = {}
    pending_chapter = None

    for raw_line in index_text.split('\n'):
        line = re.sub(r'\s+', ' ', raw_line.strip())
        if not line or line.startswith('---'):
            continue

        kw_same = re.match(r'^(?:chapter|unit|module|part|topic)\s+(\d+)\s*[:.\-]?\s+(.+)$', line, re.IGNORECASE)
        kw_split = re.match(r'^(?:chapter|unit|module|part|topic)\s+(\d+)\s*[:.\-]?\s*$', line, re.IGNORECASE)
        num_same = re.match(r'^(\d+)\s*[:.\-]+\s+([A-Z].+)$', line)
        compact = re.match(r'^(\d+)\s+([A-Z][A-Za-z][^\d.]{3,})$', line)

        if kw_same:
            num = int(kw_same.group(1))
            title = clean_title(kw_same.group(2))
            if is_chapter_title(title):
                chapter_map[num] = title
                pending_chapter = None
            else:
                pending_chapter = num
            continue

        if kw_split:
            pending_chapter = int(kw_split.group(1))
            continue

        if num_same:
            num = int(num_same.group(1))
            if 1 <= num <= 99 and num not in chapter_map:
                title = clean_title(num_same.group(2))
                if is_chapter_title(title):
                    chapter_map[num] = title
                    pending_chapter = None
            continue

        if pending_chapter is not None:
            title = clean_title(line)
            if is_chapter_title(title):
                chapter_map[pending_chapter] = title
                pending_chapter = None
            continue

        if compact:
            num = int(compact.group(1))
            if 1 <= num <= 99 and num not in chapter_map:
                title = clean_title(compact.group(2))
                if is_chapter_title(title):
                    chapter_map[num] = title

    return chapter_map


def chapter_num_from_exercise_id(exercise_id: str):
    """Extract chapter number from 'Exercise 2.3' → 2"""
    m = re.search(r'(\d+)', exercise_id)
    return int(m.group(1)) if m else None


def save_uploaded_pdf(uploaded_file, prefix: str) -> str:
    """Persist a Streamlit upload to a unique temp file for subprocess OCR.

    Keeps the original extension so text files (.txt) work alongside PDFs.
    """
    name = getattr(uploaded_file, "name", "") or ""
    suffix = os.path.splitext(name)[1].lower()
    if suffix not in (".pdf", ".txt", ".md"):
        suffix = ".pdf"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix=f"{prefix}_")
    tmp.write(uploaded_file.getvalue())
    tmp.close()
    return tmp.name


def list_docs_pdfs(folder: str = "docs") -> list:
    """List available PDF/text files inside the docs folder."""
    if not os.path.exists(folder):
        return []
    return sorted(
        [f for f in os.listdir(folder) if f.lower().endswith((".pdf", ".txt"))]
    )


def show_extraction_error(label: str, error: Exception):
    st.error(f"{label} extraction failed.")
    message = str(error).strip()
    if message:
        with st.expander("Details"):
            st.code(message)


def evaluate_predictions(df: pd.DataFrame, truth_col: str, pred_col: str) -> dict:
    eval_df = df[[truth_col, pred_col]].copy()
    eval_df[truth_col] = eval_df[truth_col].astype(str).str.strip()
    eval_df[pred_col] = eval_df[pred_col].astype(str).str.strip()
    eval_df = eval_df[(eval_df[truth_col] != "") & (eval_df[pred_col] != "")]
    if eval_df.empty:
        raise ValueError("No usable rows found for evaluation.")

    eval_df["Correct"] = eval_df[truth_col] == eval_df[pred_col]
    accuracy = float(eval_df["Correct"].mean())

    per_class = (
        eval_df.groupby(truth_col)["Correct"]
        .agg(["count", "sum", "mean"])
        .reset_index()
        .rename(columns={
            truth_col: "Chapter",
            "count": "Samples",
            "sum": "Correct",
            "mean": "Accuracy",
        })
    )
    per_class["Accuracy"] = (per_class["Accuracy"] * 100).round(2)
    per_class["Correct"] = per_class["Correct"].astype(int)

    confusion = pd.crosstab(
        eval_df[truth_col],
        eval_df[pred_col],
        rownames=["Actual"],
        colnames=["Predicted"],
        dropna=False,
    )

    return {
        "accuracy": accuracy,
        "total": len(eval_df),
        "correct": int(eval_df["Correct"].sum()),
        "details": eval_df,
        "per_class": per_class,
        "confusion": confusion,
    }


# ─────────────────────────────────────────────
# HOME PAGE
# ─────────────────────────────────────────────
if page == "🏠 Home":
    st.title("📚 Question Analyzer")
    st.markdown("### Analyze any textbook or question paper — chapter by chapter.")

    if st.session_state.pipeline_error:
        st.warning(
            f"⚠️ **OCR Not Fully Available:** {st.session_state.pipeline_error}\n\n"
            "Install with: `pip install paddleocr paddlepaddle`"
        )

    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            """
            ### 📄 Step 1 — OCR Extraction
            Upload your **textbook PDF** (exercises) and **question paper PDF**.
            Optionally provide the book's **index/ToC** to map chapter numbers to names.

            👉 Outputs two CSVs ready for analysis.
            """
        )
    with col2:
        st.info(
            """
            ### 🧠 Step 2 — Train Model
            Use the **exercise questions CSV** (with chapter labels extracted from the book)
            to train a **BERT classifier**.

            👉 The model learns which questions belong to which chapter.
            """
        )
    with col3:
        st.info(
            """
            ### 📊 Step 3 — Analyze & Results
            Run the trained model on the **question paper CSV**.
            See **chapter-wise weightage**: how many questions from each chapter appear.

            👉 Export results to CSV.
            """
        )

    st.markdown("---")
    st.markdown(
        """
        **How the pieces fit together:**

        ```
        Textbook PDF ──► OCR ──► Exercise Questions + Chapter Names
                                         │
        Question Paper PDF ──► OCR ──► Paper Questions
                                         │
                                         ▼
                              Train BERT on Exercise CSV
                                         │
                                         ▼
                             Classify Question Paper Questions
                                         │
                                         ▼
                              Chapter-wise Weightage Report
        ```
        """
    )


    # ─────────────────────────────────────────────
    # Download All Outputs
    # ─────────────────────────────────────────────
    st.markdown("---")
    st.subheader("⬇️ Download All Outputs")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.session_state.exercise_df is not None:
            csv_ex = st.session_state.exercise_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Exercise Questions CSV",
                data=csv_ex,
                file_name="exercise_questions.csv",
                mime="text/csv",
                key="home_dl_ex",
            )
        else:
            st.caption("Exercise CSV not available")
    with col2:
        if st.session_state.paper_df is not None:
            csv_paper = st.session_state.paper_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Question Paper CSV",
                data=csv_paper,
                file_name="question_paper.csv",
                mime="text/csv",
                key="home_dl_paper",
            )
        else:
            st.caption("Question Paper CSV not available")
    with col3:
        if st.session_state.analysis_results is not None:
            csv_out = st.session_state.analysis_results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Analysis Results CSV",
                data=csv_out,
                file_name="chapter_analysis_results.csv",
                mime="text/csv",
                key="home_dl_results",
            )
        else:
            st.caption("Analysis Results not available")
    with col4:
        if st.session_state.evaluation_results is not None:
            csv_eval = st.session_state.evaluation_results["details"].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Accuracy Details CSV",
                data=csv_eval,
                file_name="model_accuracy_details.csv",
                mime="text/csv",
                key="home_dl_eval",
            )
        else:
            st.caption("Accuracy Details not available")


# ─────────────────────────────────────────────
# STEP 1 — OCR EXTRACTION
# ─────────────────────────────────────────────
elif page == "📄 Step 1: OCR Extraction":
    st.title("📄 Step 1: OCR Extraction")
    st.markdown(
        "Extract questions from your **textbook** and **question paper** using OCR. "
        "Optionally, upload the book's **index / table of contents** to get chapter names."
    )

    if st.session_state.pipeline_error:
        st.error(
            f"❌ Pipeline error: {st.session_state.pipeline_error}\n\n"
            "Install with: `pip install paddleocr paddlepaddle`"
        )

    st.markdown("---")

    # ── Section A: Textbook ──────────────────
    st.subheader("📖 A. Textbook PDF (Exercise Questions)")
    docs_pdfs = list_docs_pdfs("docs")
    col1, col2 = st.columns([2, 1])

    with col1:
        book_pdf = st.file_uploader(
            "Upload textbook PDF",
            type=["pdf", "txt"],
            key="book_pdf_upload",
            help="The model will extract exercise questions (e.g., 'Exercise 2.1')",
        )
        if docs_pdfs:
            book_doc_choice = st.selectbox(
                "Or choose a PDF from the repo docs folder",
                ["None"] + docs_pdfs,
                key="book_pdf_docs",
            )
            if book_doc_choice != "None":
                st.info(f"Using `docs/{book_doc_choice}` as textbook PDF.")
        else:
            book_doc_choice = "None"
    with col2:
        st.markdown("**Page range for exercises:**")
        book_start = st.number_input("Start page", min_value=0, value=0, step=1, key="book_start")
        book_end_raw = st.number_input("End page (leave 0 for all pages)", min_value=0, value=0, step=1, key="book_end")
        book_end = None if book_end_raw == 0 else int(book_end_raw)

    # ── Section B: Book Index / ToC ──────────
    st.subheader("🗂️ B. Book Index / Table of Contents (for Chapter Names)")
    st.caption(
        "Upload the index/ToC pages so we can map chapter numbers to chapter names. "
        "You can upload the same PDF with a different page range, or a separate file."
    )
    col3, col4 = st.columns([2, 1])
    with col3:
        index_pdf = st.file_uploader(
            "Upload index PDF (or same book)",
            type=["pdf", "txt"],
            key="index_pdf_upload",
            help="Pages containing the table of contents or chapter index",
        )
        if docs_pdfs:
            index_doc_choice = st.selectbox(
                "Or choose a PDF from the repo docs folder",
                ["None"] + docs_pdfs,
                key="index_pdf_docs",
            )
        else:
            index_doc_choice = "None"
    with col4:
        st.markdown("**Page range for index:**")
        idx_start = st.number_input("Start page", min_value=0, value=0, step=1, key="idx_start")
        idx_end_raw = st.number_input("End page (leave 0 for all pages)", min_value=0, value=0, step=1, key="idx_end")
        idx_end = None if idx_end_raw == 0 else int(idx_end_raw)

    # ── Section C: Question Paper ────────────
    st.subheader("📋 C. Question Paper PDF")
    col5, col6 = st.columns([2, 1])
    with col5:
        paper_pdf = st.file_uploader(
            "Upload question paper PDF",
            type=["pdf", "txt"],
            key="paper_pdf_upload",
            help="The paper from which we extract numbered questions (Q1, Q2, ...)",
        )
        if docs_pdfs:
            paper_doc_choice = st.selectbox(
                "Or choose a PDF from the repo docs folder",
                ["None"] + docs_pdfs,
                key="paper_pdf_docs",
            )
            if paper_doc_choice != "None":
                st.info(f"Using `docs/{paper_doc_choice}` as question paper PDF.")
        else:
            paper_doc_choice = "None"
    with col6:
        st.markdown("**Page range:**")
        paper_start = st.number_input("Start page", min_value=0, value=0, step=1, key="paper_start")
        paper_end_raw = st.number_input("End page (leave 0 for all pages)", min_value=0, value=0, step=1, key="paper_end")
        paper_end = None if paper_end_raw == 0 else int(paper_end_raw)

    st.markdown("---")

    if st.button("🔍 Run OCR & Extract", key="run_ocr_btn", type="primary"):
        pipeline = st.session_state.pipeline

        chosen = [
            p for p in (
                book_pdf, index_pdf, paper_pdf,
            ) if p is not None
        ] + [
            f"docs/{c}" for c in (book_doc_choice, index_doc_choice, paper_doc_choice) if c != "None"
        ]

        if pipeline is None:
            st.error("Pipeline not initialised. Check OCR dependencies.")
        elif not chosen:
            st.warning("Please upload at least one file or choose one from the docs folder.")
        else:
            progress = st.progress(0)
            status = st.empty()
            successful_extractions = 0

            # ── Extract index (chapter names) ──
            chapter_map = {}
            index_path = None
            delete_index_tmp = False
            if index_pdf is not None:
                index_path = save_uploaded_pdf(index_pdf, "index")
                delete_index_tmp = True
            elif index_doc_choice != "None":
                index_path = os.path.join("docs", index_doc_choice)

            if index_path is not None:
                status.info("🗂️ Extracting chapter names from index…")
                try:
                    raw_index = pipeline.ocr_processor.extract_text(index_path, idx_start, idx_end)
                    chapter_map = parse_chapter_index(raw_index)
                    successful_extractions += 1
                    if chapter_map:
                        st.success(f"✅ Found {len(chapter_map)} chapter names from index.")
                    else:
                        st.warning(
                            "⚠️ Could not auto-detect chapter names from index. "
                            "Exercise questions will use the exercise ID as chapter label."
                        )
                except Exception as e:
                    show_extraction_error("Index", e)
                finally:
                    if delete_index_tmp and index_path and os.path.exists(index_path):
                        os.remove(index_path)
            st.session_state.chapter_map = chapter_map
            progress.progress(20)

            # ── Extract exercises from textbook ──
            exercise_rows = []
            book_src_path = None
            delete_book_tmp = False
            if book_pdf is not None:
                book_src_path = save_uploaded_pdf(book_pdf, "book")
                delete_book_tmp = True
            elif book_doc_choice != "None":
                book_src_path = os.path.join("docs", book_doc_choice)

            if book_src_path is not None:
                status.info("📖 Extracting exercise questions from textbook…")
                try:
                    raw_text = pipeline.ocr_processor.extract_text(book_src_path, book_start, book_end)
                    exercises = pipeline.ocr_processor.extract_exercise_questions(raw_text)
                    successful_extractions += 1

                    for q in exercises:
                        chapter_num = chapter_num_from_exercise_id(q.get("exercise_id", ""))
                        chapter_name = (
                            chapter_map.get(chapter_num, f"Chapter {chapter_num}")
                            if chapter_num
                            else q.get("exercise_id", "Unknown")
                        )
                        exercise_rows.append({
                            "exercise_id": q.get("exercise_id", ""),
                            "Question Text": q.get("question_text", ""),
                            "Chapter_name": chapter_name,
                        })
                    st.success(f"✅ Extracted {len(exercise_rows)} exercise questions.")
                except Exception as e:
                    show_extraction_error("Textbook", e)
                finally:
                    if delete_book_tmp and os.path.exists(book_src_path):
                        os.remove(book_src_path)

            progress.progress(60)
            if exercise_rows:
                st.session_state.exercise_df = pd.DataFrame(exercise_rows)

            # ── Extract question paper ──
            paper_rows = []
            paper_src_path = None
            delete_paper_tmp = False
            if paper_pdf is not None:
                paper_src_path = save_uploaded_pdf(paper_pdf, "paper")
                delete_paper_tmp = True
            elif paper_doc_choice != "None":
                paper_src_path = os.path.join("docs", paper_doc_choice)

            if paper_src_path is not None:
                status.info("📋 Extracting questions from question paper…")
                try:
                    raw_text = pipeline.ocr_processor.extract_text(paper_src_path, paper_start, paper_end)
                    questions = pipeline.ocr_processor.extract_question_papers(raw_text)
                    successful_extractions += 1

                    for q in questions:
                        paper_rows.append({
                            "question_id": q.get("question_id", ""),
                            "Question Text": q.get("question_text", ""),
                        })
                    st.success(f"✅ Extracted {len(paper_rows)} question paper questions.")
                except Exception as e:
                    show_extraction_error("Question paper", e)
                finally:
                    if delete_paper_tmp and os.path.exists(paper_src_path):
                        os.remove(paper_src_path)

            progress.progress(90)
            if paper_rows:
                st.session_state.paper_df = pd.DataFrame(paper_rows)

            progress.progress(100)
            if successful_extractions:
                status.success("✅ Extraction complete. Scroll down to review & download CSVs.")
            else:
                status.error("No files were extracted successfully. Open the error details above.")

    # ── Show results & download ──────────────
    if st.session_state.exercise_df is not None:
        st.markdown("---")
        st.subheader("📖 Extracted Exercise Questions")
        st.dataframe(st.session_state.exercise_df, use_container_width=True)

        csv_ex = st.session_state.exercise_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Exercise Questions CSV",
            data=csv_ex,
            file_name="exercise_questions.csv",
            mime="text/csv",
            key="dl_exercise",
        )
        st.caption("👆 Use this CSV in **Step 2** to train the BERT model.")

    if st.session_state.paper_df is not None:
        st.markdown("---")
        st.subheader("📋 Extracted Question Paper Questions")
        st.dataframe(st.session_state.paper_df, use_container_width=True)

        csv_paper = st.session_state.paper_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Question Paper CSV",
            data=csv_paper,
            file_name="question_paper.csv",
            mime="text/csv",
            key="dl_paper",
        )
        st.caption("👆 Use this CSV in **Step 3** to analyze chapter-wise weightage.")

    if st.session_state.chapter_map:
        st.markdown("---")
        st.subheader("🗂️ Detected Chapter Names")
        chap_df = pd.DataFrame(
            [{"Chapter #": k, "Chapter Name": v} for k, v in sorted(st.session_state.chapter_map.items())]
        )
        st.dataframe(chap_df, use_container_width=True)


# ─────────────────────────────────────────────
# STEP 2 — TRAIN MODEL
# ─────────────────────────────────────────────
elif page == "🧠 Step 2: Train Model":
    st.title("🧠 Step 2: Train the BERT Model")
    st.markdown(
        "Train the BERT classifier on the **exercise questions CSV** (which has `Question Text` "
        "and `Chapter_name` columns). The model learns to predict which chapter a question belongs to."
    )

    if not (st.session_state.exercise_df is not None or True):
        st.info("ℹ️ Complete Step 1 first to auto-populate the training data.")

    st.markdown("---")

    # Source selection
    src = st.radio(
        "Training data source",
        ["Use data from Step 1 (auto)", "Upload a CSV manually"],
        key="train_src",
    )

    train_df = None

    if src == "Use data from Step 1 (auto)":
        if st.session_state.exercise_df is not None:
            train_df = st.session_state.exercise_df
            st.success(f"✅ Using {len(train_df)} exercise questions from Step 1.")
            st.dataframe(train_df.head(), use_container_width=True)
        else:
            st.warning("⚠️ No exercise data found from Step 1. Please complete Step 1 first, or upload a CSV manually.")
    else:
        uploaded_csv = st.file_uploader(
            "Upload training CSV (must have 'Question Text' and 'Chapter_name' columns)",
            type=["csv"],
            key="manual_train_csv",
        )
        if uploaded_csv:
            train_df = pd.read_csv(uploaded_csv)
            st.write("### Preview:")
            st.dataframe(train_df.head(), use_container_width=True)

    if train_df is not None:
        # Normalize schema so any CSV column layout works (BOM, aliases, casing)
        try:
            from app.bert_analyzer import normalize_dataframe
            train_df = normalize_dataframe(train_df, require_label=True)
        except Exception as e:
            st.error(f"❌ {e}\n\nExpected columns: a question column (`Question Text`/`question`) "
                     "and a label column (`Chapter_name`/`Chapter`/`label`).")
            train_df = None

    if train_df is not None:
        required_cols = {"Question Text", "Chapter_name"}
        if not required_cols.issubset(set(train_df.columns)):
            st.error(f"❌ CSV must contain columns: {required_cols}. Found: {set(train_df.columns)}")
        else:
            # Chapter distribution
            st.markdown("**Chapter distribution in training data:**")
            chap_counts = train_df["Chapter_name"].value_counts()
            st.bar_chart(chap_counts)

            st.markdown("---")
            st.subheader("⚙️ Training Parameters")
            col1, col2, col3 = st.columns(3)
            with col1:
                batch_size = st.slider("Batch Size", 4, 32, 8)
            with col2:
                num_epochs = st.slider("Epochs", 5, 20, 13)
            with col3:
                learning_rate = st.selectbox(
                    "Learning Rate",
                    [1e-5, 3e-5, 4e-5, 8e-5],
                    index=2,
                    format_func=lambda x: f"{x:.0e}",
                )

            if st.button("🚀 Start Training", key="train_btn", type="primary"):
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="training_")
                tmp_csv = tmp.name
                tmp.close()
                train_df.to_csv(tmp_csv, index=False)
                try:
                    progress = st.progress(0)
                    status = st.empty()
                    status.info("⏳ Training BERT model… this may take several minutes.")
                    progress.progress(10)

                    st.session_state.pipeline.train_bert_model(
                        tmp_csv,
                        batch_size=batch_size,
                        num_epochs=num_epochs,
                        learning_rate=learning_rate,
                    )

                    st.session_state.model_trained = True
                    progress.progress(90)

                    # Save model
                    model_dir = MODEL_DIR
                    st.session_state.pipeline.save_bert_model(model_dir)
                    progress.progress(100)

                    status.success(f"✅ Model trained and saved to `{model_dir}`!")
                    st.info("👉 Now go to **Step 3** to analyze the question paper.")

                except Exception as e:
                    st.error(f"❌ Training failed: {e}")
                finally:
                    if os.path.exists(tmp_csv):
                        os.remove(tmp_csv)


# ─────────────────────────────────────────────
# STEP 3 — ANALYZE & RESULTS
# ─────────────────────────────────────────────
elif page == "📊 Step 3: Analyze & Results":
    st.title("📊 Step 3: Analyze Question Paper & View Results")
    st.markdown(
        "Use the trained BERT model to classify every question in the **question paper** "
        "by chapter, then see the **chapter-wise weightage**."
    )

    # Load pre-trained model if not already loaded
    if not st.session_state.model_trained:
        with st.spinner("Loading model…"):
            try:
                st.session_state.pipeline.load_bert_model(MODEL_DIR)
                st.session_state.model_trained = True
                st.success("Pre-trained model loaded successfully.")
            except Exception as e:
                st.error(
                    f"Failed to load pre-trained model: {e}. "
                    "Ensure the model files exist in data/models/bert_model, "
                    "or train a model in Step 2."
                )

    st.markdown("---")

    # Source selection
    src = st.radio(
        "Question paper source",
        ["Use data from Step 1 (auto)", "Upload a CSV manually"],
        key="paper_src",
    )

    paper_df = None

    if src == "Use data from Step 1 (auto)":
        if st.session_state.paper_df is not None:
            paper_df = st.session_state.paper_df
            st.success(f"✅ Using {len(paper_df)} questions from Step 1.")
            st.dataframe(paper_df.head(), use_container_width=True)
        else:
            st.warning("⚠️ No question paper data from Step 1. Please complete Step 1 first, or upload a CSV manually.")
    else:
        uploaded_paper = st.file_uploader(
            "Upload question paper CSV (must have 'Question Text' column)",
            type=["csv"],
            key="manual_paper_csv",
        )
        if uploaded_paper:
            paper_df = pd.read_csv(uploaded_paper)
            try:
                from app.bert_analyzer import normalize_dataframe
                paper_df = normalize_dataframe(paper_df, require_label=False)
            except Exception as e:
                st.error(f"❌ {e}\nExpected a question column such as `Question Text`.")
                paper_df = None
            if paper_df is not None:
                st.dataframe(paper_df.head(), use_container_width=True)

    if paper_df is not None and "Question Text" not in paper_df.columns:
        st.error("❌ CSV must contain a 'Question Text' column.")
        paper_df = None

    if paper_df is not None:
        batch_size = st.slider("Prediction batch size", 4, 32, 8, key="prediction_batch_size")
        if st.button("🔬 Classify Questions", key="classify_btn", type="primary"):
            if not st.session_state.model_trained:
                st.error("❌ Model is not available. Please ensure the model files exist.")
            else:
                try:
                    status = st.empty()
                    status.info("🧠 Classifying questions with BERT…")

                    questions = paper_df["Question Text"].tolist()
                    predictions = st.session_state.pipeline.classify_questions(
                        questions,
                        batch_size=batch_size,
                    )

                    result_df = paper_df.copy()
                    result_df["Predicted Chapter"] = [p["predicted_chapter"] for p in predictions]
                    result_df["Confidence"] = [p["confidence"] for p in predictions]

                    st.session_state.analysis_results = result_df
                    status.success("✅ Classification complete!")

                except Exception as e:
                    st.error(f"❌ Classification failed: {e}")

    # ── Results display ──
    if st.session_state.analysis_results is not None:
        results_df = st.session_state.analysis_results
        st.markdown("---")
        st.subheader("📋 Classified Questions")
        st.dataframe(results_df, use_container_width=True)

        st.markdown("---")
        st.subheader("📊 Chapter-wise Weightage")

        weightage = results_df["Predicted Chapter"].value_counts()
        total = len(results_df)

        # Percentage table
        weightage_df = pd.DataFrame({
            "Chapter": weightage.index,
            "Questions": weightage.values,
            "Weightage (%)": (weightage.values / total * 100).round(1),
        }).reset_index(drop=True)

        col1, col2 = st.columns([1, 1])
        with col1:
            st.dataframe(weightage_df, use_container_width=True)
        with col2:
            st.bar_chart(weightage)

        # Summary metrics
        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Questions", total)
        m2.metric("Chapters Covered", len(weightage))
        top_chapter = weightage.idxmax()
        m3.metric("Most Tested Chapter", top_chapter)

        # Download
        st.markdown("---")
        csv_out = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Full Results CSV",
            data=csv_out,
            file_name="chapter_analysis_results.csv",
            mime="text/csv",
            key="dl_results",
        )
        csv_wt = weightage_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Chapter Weightage CSV",
            data=csv_wt,
            file_name="chapter_weightage.csv",
            mime="text/csv",
            key="dl_weightage",
        )


# ─────────────────────────────────────────────
# STEP 4 — MODEL ACCURACY
# ─────────────────────────────────────────────
elif page == "🎯 Step 4: Model Accuracy":
    st.title("🎯 Step 4: Model Accuracy")
    st.markdown(
        "Evaluate the trained model against labeled questions. Use a CSV with `Question Text` "
        "and a true chapter column, or evaluate the current Step 3 results if they already include labels."
    )

    if not st.session_state.model_trained:
        with st.spinner("Loading model…"):
            try:
                st.session_state.pipeline.load_bert_model(MODEL_DIR)
                st.session_state.model_trained = True
                st.success("Model loaded successfully.")
            except Exception as e:
                st.warning(f"Could not load model: {e}")

    st.markdown("---")

    source = st.radio(
        "Evaluation source",
        ["Upload labeled CSV", "Use Step 3 results"],
        key="eval_source",
    )

    eval_df = None
    if source == "Upload labeled CSV":
        uploaded_eval = st.file_uploader(
            "Upload labeled CSV",
            type=["csv"],
            key="eval_csv",
            help="Required: Question Text plus a true chapter/label column.",
        )
        if uploaded_eval is not None:
            eval_df = pd.read_csv(uploaded_eval)
            st.dataframe(eval_df.head(), use_container_width=True)
    else:
        if st.session_state.analysis_results is not None:
            eval_df = st.session_state.analysis_results.copy()
            st.dataframe(eval_df.head(), use_container_width=True)
        else:
            st.info("Run Step 3 first, or upload a labeled CSV.")

    if eval_df is not None:
        columns = list(eval_df.columns)
        if "Question Text" not in columns:
            st.error("Evaluation data must include a `Question Text` column.")
        else:
            label_candidates = [
                col for col in columns
                if col.lower() in {
                    "chapter_name",
                    "chapter",
                    "actual chapter",
                    "true chapter",
                    "label",
                    "actual label",
                }
            ]
            prediction_candidates = [
                col for col in columns
                if col.lower() in {"predicted chapter", "predicted_chapter", "prediction"}
            ]

            truth_col = st.selectbox(
                "True chapter column",
                columns,
                index=columns.index(label_candidates[0]) if label_candidates else 0,
                key="eval_truth_col",
            )

            if prediction_candidates:
                pred_col = prediction_candidates[0]
                st.caption(f"Using existing prediction column: `{pred_col}`")
                needs_prediction = False
            else:
                pred_col = "Predicted Chapter"
                needs_prediction = True

            batch_size = st.slider("Evaluation batch size", 4, 32, 8, key="eval_batch_size")

            if st.button("Calculate Accuracy", key="eval_btn", type="primary"):
                if not st.session_state.model_trained:
                    st.error("Ensure the model is loaded before evaluating.")
                else:
                    try:
                        status = st.empty()
                        work_df = eval_df.copy()

                        if needs_prediction:
                            status.info("Classifying labeled questions...")
                            predictions = st.session_state.pipeline.classify_questions(
                                work_df["Question Text"].tolist(),
                                batch_size=batch_size,
                            )
                            work_df[pred_col] = [p["predicted_chapter"] for p in predictions]
                            work_df["Confidence"] = [p["confidence"] for p in predictions]

                        results = evaluate_predictions(work_df, truth_col, pred_col)
                        st.session_state.evaluation_results = results
                        status.success("Accuracy calculation complete.")
                    except Exception as e:
                        st.error(f"Accuracy calculation failed: {e}")

    if st.session_state.evaluation_results is not None:
        results = st.session_state.evaluation_results
        st.markdown("---")

        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{results['accuracy'] * 100:.2f}%")
        m2.metric("Correct", f"{results['correct']} / {results['total']}")
        m3.metric("Classes", len(results["per_class"]))

        st.subheader("Per-Chapter Accuracy")
        st.dataframe(results["per_class"], use_container_width=True)

        st.subheader("Confusion Matrix")
        st.dataframe(results["confusion"], use_container_width=True)

        st.subheader("Row-Level Results")
        st.dataframe(results["details"], use_container_width=True)

        csv_eval = results["details"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Accuracy Details CSV",
            data=csv_eval,
            file_name="model_accuracy_details.csv",
            mime="text/csv",
            key="dl_eval_details",
        )

# ─────────────────────────────────────────────
# Footer
# ─────
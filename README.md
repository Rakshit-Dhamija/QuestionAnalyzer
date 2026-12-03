# 📚 Question Analyzer

An end-to-end system that extracts questions from textbook PDFs and question papers using **OCR**, classifies each question by **chapter/topic** with a fine-tuned **BERT** model, and produces **chapter-wise weightage** reports through a **Streamlit** web interface.

Given a textbook (with exercises) and an exam question paper, the tool learns which chapter each exercise belongs to, then predicts the chapter of every question on the paper — revealing how much each chapter is actually tested.

---

## ✨ Features

- **OCR extraction** — Pulls text from PDFs. Text-based PDFs use the embedded text layer (via PyMuPDF); scanned PDFs fall back to **PaddleOCR** running in an isolated worker process to avoid Paddle/PyTorch conflicts.
- **Two extraction modes**
  - *Exercise questions* — patterns like `Exercise 2.1`, `Ex 2.1.1`, or numbered "Review Questions / Problems / Self-Test" sections.
  - *Question paper questions* — patterns like `Q1.`, `Q.2(a)`, `Question 3`, `1.`, `2)`.
- **Chapter-name mapping** — Parses the book's index / table of contents to map chapter numbers to real chapter names.
- **BERT classification** — Fine-tunes `bert-base-uncased` with a linear classification head (max length 64) to predict a question's chapter.
- **Chapter-wise weightage** — Counts and visualizes how many questions come from each chapter, with percentages.
- **Model accuracy check** — Evaluates predictions against labeled data with per-chapter accuracy and a confusion matrix.
- **Caching** — Each OCR result is content-hashed and cached in `data/cache/ocr/`, so re-runs are instant.
- **CSV in / CSV out** — Every step can be driven by uploaded CSVs, so the pipeline works with data from outside the app too.

---

## 🔄 How It Works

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

The web app mirrors this as three steps:

1. **Step 1 — OCR Extraction**: upload textbook, index/ToC, and question paper (or pick samples from `docs/`); get two CSVs.
2. **Step 2 — Train Model**: train the BERT classifier on the exercise CSV and save it to `data/models/bert_model/`.
3. **Step 3 — Analyze & Results**: run the trained model on the question paper CSV and view/export chapter weightage.
   *(A Step 4 "Model Accuracy" page also exists in the code.)*

---

## 📁 Project Structure

```
QuestionAnalyzer/
├── app/
│   ├── web-app-new.py        # Streamlit UI (main entry point)
│   ├── web-app.py            # Legacy/standalone script
│   ├── pipeline.py           # QuestionAnalysisPipeline — unified API
│   ├── ocr_processor.py      # OCRProcessor — text & question extraction
│   ├── ocr_worker.py         # Isolated PaddleOCR subprocess
│   ├── bert_analyzer.py      # BERTQuestionAnalyzer — train/predict/save
│   └── config.py             # Config classes
├── data/
│   ├── processed/            # Training CSVs and results
│   ├── models/bert_model/    # Saved BERT model, tokenizer, label map
│   └── cache/ocr/            # Cached OCR output (content-hashed)
├── docs/                     # Sample textbook/question-paper PDFs
├── notebooks/                # Original exploratory notebooks (legacy)
├── scripts/
│   └── pipeline_examples.py  # Four runnable usage examples
├── ocr_scans/                # Saved page images + raw text per OCR run
├── requirements.txt          # Core dependencies
├── requirements-ocr.txt      # Optional OCR-only dependencies
├── Dockerfile
└── runtime.txt               # python-3.10.13
```

---

## 🛠️ Requirements

- **Python 3.10** (see [runtime.txt](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/runtime.txt))
- **Core**: `numpy`, `pandas`, `streamlit`, `pymupdf`, `pillow`, `torch`, `transformers`, `tensorflow`, `protobuf`
- **OCR (optional)**: `paddlepaddle==3.3.0`, `paddleocr==3.3.2`

TensorFlow is intentionally disabled at runtime (`USE_TF=0`) to avoid protobuf conflicts with PaddlePaddle; BERT runs purely on PyTorch.

---

## 🚀 Installation

```bash
# 1. Clone and enter the project
cd QuestionAnalyzer

# 2. (Recommended) create a virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS/Linux

# 3. Install core dependencies
pip install -r requirements.txt
```

OCR is only needed for **scanned** PDFs. Install it on CPU with the PaddlePaddle index:

```bash
pip install -r requirements-ocr.txt -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
```

> If you see Paddle native-library errors, make sure only the **CPU** Paddle build is installed (no `paddlepaddle-gpu`), then fully restart Streamlit.

---

## ▶️ Usage

### Web interface

```bash
streamlit run app/web-app-new.py
```

Then follow **Step 1 → Step 2 → Step 3** in the sidebar. Sample PDFs in `docs/` can be selected directly from the dropdowns.

### Python API

```python
from app.pipeline import QuestionAnalysisPipeline

pipeline = QuestionAnalysisPipeline()

# Train on labeled exercises (columns: Question Text, Chapter_name)
pipeline.train_bert_model("data/processed/final_questions.csv",
                          batch_size=8, num_epochs=13, learning_rate=4e-5)
pipeline.save_bert_model("data/models/bert_model")

# Classify questions from a PDF end-to-end
results = pipeline.process_pdf("docs/Primer.pdf",
                               extraction_type="both",  # 'exercise' | 'paper' | 'both'
                               page_start=0, page_end=50)
pipeline.save_results_to_csv(results)
print(pipeline.get_summary(results))
```

More examples (train, process, batch, load-and-predict) live in [pipeline_examples.py](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/scripts/pipeline_examples.py).

---

## 📥 Input Data Format

Training and evaluation CSVs are validated and normalized to two canonical columns:

| Column | Meaning |
|--------|---------|
| `Question Text` | The question text |
| `Chapter_name` | The chapter/topic label |

Flexible aliases are accepted (e.g. `question`, `text` for the question; `chapter`, `label`, `topic` for the label), along with BOM-prefixed headers and case/space variations.

---

## 📤 Output Format

Analyzed-question CSVs contain:

```
exercise_id   | question_text            | type     | predicted_chapter        | confidence
Exercise 2.1  | What is a pointer?       | exercise | Pointers and Dynamic...  | 85.32%
Q1            | Explain inheritance      | paper    | Inheritance              | 92.15%
```

Step 3 also exports a **chapter weightage** CSV (`Chapter`, `Questions`, `Weightage (%)`).

---

## ⚙️ Configuration

- **Model directory**: defaults to `data/models/bert_model`; override with the `QUESTION_ANALYZER_MODEL_DIR` environment variable.
- **App config**: [config.py](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/app/config.py) defines `DevelopmentConfig`, `ProductionConfig`, and `TestingConfig`.
- **Training defaults**: `batch_size=8`, `num_epochs=13`, `learning_rate=4e-5`, `max_length=64` (all adjustable from the UI or API).

---

## 🐳 Docker

```bash
docker build -t question-analyzer .
docker run -p 8501:8501 question-analyzer
```

The image is based on `python:3.10` and starts the Streamlit server.

---

## 🧩 Core Modules

| Module | Class | Responsibility |
|--------|-------|----------------|
| [pipeline.py](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/app/pipeline.py) | `QuestionAnalysisPipeline` | Unified train → extract → classify → save workflow |
| [ocr_processor.py](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/app/ocr_processor.py) | `OCRProcessor` | PDF/text extraction and question parsing |
| [bert_analyzer.py](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/app/bert_analyzer.py) | `BERTQuestionAnalyzer` | Train, predict, save/load the BERT classifier |
| [ocr_worker.py](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/app/ocr_worker.py) | — | Runs PaddleOCR out-of-process |

---

## 🩺 Troubleshooting

| Symptom | Fix |
|---------|-----|
| OCR errors / Paddle import failure | Ensure only CPU Paddle is installed; restart Streamlit fully. |
| "No embedded text layer" | The PDF is scanned — install OCR support (`requirements-ocr.txt`). |
| Poor OCR quality | Increase the render scale (`fitz.Matrix`) or narrow the page range. |
| Inaccurate predictions | Train with more labeled data, or tune epochs/learning rate. |
| Out of memory | Reduce `batch_size` or process fewer pages at once. |

Additional notes are in [TROUBLESHOOTING_PADDLEOCR.md](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/TROUBLESHOOTING_PADDLEOCR.md) and [USING_WITHOUT_OCR.md](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/USING_WITHOUT_OCR.md).

---

## 📓 Legacy Notebooks

The `notebooks/` folder holds the original exploratory work that the modular code now replaces:

| Notebook | Replaced by |
|----------|-------------|
| `extractQuestions.ipynb` | `app/ocr_processor.py` |
| `Bert_mode.ipynb` | `app/bert_analyzer.py` |
| `data_manipulate.ipynb` | `app/pipeline.py` |

See [PIPELINE_README.md](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/PIPELINE_README.md) for the full API reference and [STRUCTURE.md](file:///c:/Users/raksh/Documents/GitHub/QuestionAnalyzer/STRUCTURE.md) for folder details.

---

## 📄 License

Not yet specified.

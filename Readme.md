# Medical NLP Pipeline for Clinical Visit Notes

This project implements an **end-to-end AI system for medical transcription analysis**, including **medical entity extraction, summarization, sentiment & intent analysis, and SOAP note generation**, using the **MTS-Dialog dataset** from Microsoft’s *Clinical Visit Note Summarization Corpus*.

---

## Project Objectives

The system processes **doctor–patient conversations** and automatically:

- Extracts key **medical entities** (Symptoms, Diagnosis, Treatment, Prognosis)
- Generates a **structured medical summary**
- Performs **keyword extraction**
- Analyzes **patient sentiment and intent**
- Converts transcripts into a structured **SOAP note**

---

## Dataset Used

**MTS-Dialog – Training Set**

- Source: Microsoft Clinical Visit Note Summarization Corpus  
- Format: CSV  
- Size: ~11,000 clinical dialogue records  

🔗 Dataset link:  
https://github.com/microsoft/clinical_visit_note_summarization_corpus/blob/main/data/mts-dialog/MTS_Dataset_TrainingSet.csv

**Columns:**
- `ID` – Record identifier  
- `section_header` – Clinical note section (e.g., GENHX)  
- `section_text` – Ground-truth clinical summary  
- `dialogue` – Doctor–patient conversation transcript  

---

## Project Structure
```bash
│── main.py # Full NLP pipeline (NER, sentiment, SOAP, etc.)
│── requirements.txt # Python dependencies
│── README.md # Project documentation
│── medical_nlp_output.json # Generated output (after running)
```


---

## Installation & Setup

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install requirements
`pip install -r requirements.txt`

### 3. Install SciSpacy and medical model
```bash
pip install scispacy
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_core_sci_md-0.5.1.tar.gz
```

### 4. RUN
`python main.py`

## 🧠 NLP Pipeline Overview

This system follows a **modular, end-to-end NLP pipeline** to transform raw doctor–patient conversations into **structured clinical intelligence**.

---

### 🔹 Step 1: Data Ingestion & Preprocessing
- Load clinical dialogue data from the **MTS-Dialog CSV dataset**
- Clean text (remove extra spaces, normalize punctuation)
- Segment dialogue by **speaker roles** (Doctor vs Patient)

**Input:** Raw transcript  
**Output:** Cleaned, speaker-tagged dialogue text

---

### 🔹 Step 2: Medical Named Entity Recognition (NER)
- Uses **SciSpacy (`en_core_sci_md`)**
- Identifies clinically relevant entities:
  - **Symptoms**
  - **Diagnosis**
  - **Treatment**
  - **Prognosis**
- Aggregates entities across the entire dialogue and summary text

**Output:** Structured medical entities in list form

---

### 🔹 Step 3: Keyword Extraction
- Uses **KeyBERT** with sentence-transformer embeddings
- Extracts high-value medical phrases such as:
  - Diseases
  - Procedures
  - Medications
- Helps improve interpretability and searchability of clinical notes

**Output:** Ranked list of key medical terms

---

### 🔹 Step 4: Medical Summarization
- Converts free-text dialogue into a **structured medical summary**
- Leverages the dataset’s `section_text` as ground truth
- Extracts:
  - Current symptoms
  - Diagnosis
  - Treatment history
  - Patient status
  - Prognosis

**Output:** Medical summary in JSON format

---

### 🔹 Step 5: Sentiment Analysis
- Analyzes **patient-only utterances**
- Uses a **Transformer-based sentiment classifier**
- Sentiment categories:
  - **Anxious**
  - **Neutral**
  - **Reassured**

**Output:** Patient emotional state classification

---

### 🔹 Step 6: Intent Detection
- Uses **zero-shot classification**
- Identifies patient intent such as:
  - Reporting symptoms
  - Seeking reassurance
  - Expressing concern
  - Expressing relief

**Output:** Dominant patient intent label

---

### 🔹 Step 7: SOAP Note Generation (Bonus)
Automatically structures the conversation into a clinical **SOAP note**:

- **Subjective:** Patient complaints and history
- **Objective:** Physician observations and exam findings
- **Assessment:** Clinical summary and diagnosis
- **Plan:** Follow-up instructions and care plan

Uses a **hybrid rule-based + NLP approach** for clinical consistency.

**Output:** Fully structured SOAP note in JSON

---

### 🔹 Step 8: Output Generation
All extracted information is consolidated into a **single JSON object** per patient visit containing:
- Medical summary
- Keywords
- Sentiment & intent analysis
- SOAP note

**Final Output:** `medical_nlp_output.json`

---

### Pipeline Highlights
- Domain-specific medical NLP (not generic NLP)
- Explainable and structured outputs
- Scalable to large clinical datasets
- Suitable for academic, research, and interview submissions

---
"""
===========================================================================================================================================================================
Project Title   : Medical NLP Pipeline for Clinical Visits
Author          : Harshita Jangde

Dataset         : MTS-Dialog (Clinical Visit Note Summarization Corpus)
Dataset Source  : https://github.com/microsoft/clinical_visit_note_summarization_corpus
File            : main.py
Python Vesrion  : Python 3.10.8

Description     :
    This script implements an end-to-end Natural Language Processing (NLP)
    pipeline for analyzing doctor-patient conversations. The system performs:

Input           :
    - CSV file containing doctor-patient dialogues and clinical summaries
      (MTS_Dataset_TrainingSet.csv)


Technologies    :
    - Python 3.x
    - spaCy + SciSpacy
    - Transformers (BERT, DistilBERT, BART)
    - KeyBERT
    - Pandas, NumPy

Usage           :
    python main.py

===========================================================================================================================================================================
"""

import pandas as pd
import json
import spacy
import nltk
from keybert import KeyBERT
from transformers import pipeline

nltk.download('punkt')

# LOAD DATASET

DATA_URL = "MTS_Dataset_TrainingSet.csv"
df = pd.read_csv(DATA_URL)


# LOAD MODELS

nlp = spacy.load("en_core_sci_md")

keyword_model = KeyBERT("sentence-transformers/all-MiniLM-L6-v2")

sentiment_model = pipeline(
    "text-classification",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

intent_model = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)


# MEDICAL ENTITY EXTRACTION

def extract_medical_entities(text):
    doc = nlp(text)

    symptoms = set()
    diagnosis = set()
    treatment = set()
    prognosis = set()

    for ent in doc.ents:
        if ent.label_ in ["SYMPTOM", "DISEASE"]:
            symptoms.add(ent.text)
        if ent.label_ in ["DISEASE"]:
            diagnosis.add(ent.text)
        if ent.label_ in ["TREATMENT", "THERAPEUTIC_PROCEDURE"]:
            treatment.add(ent.text)

    if "recover" in text.lower():
        prognosis.add("Recovery expected")

    return {
        "Symptoms": list(symptoms),
        "Diagnosis": list(diagnosis),
        "Treatment": list(treatment),
        "Prognosis": list(prognosis)
    }


# KEYWORD EXTRACTION

def extract_keywords(text):
    keywords = keyword_model.extract_keywords(
        text,
        keyphrase_ngram_range=(1, 3),
        stop_words='english',
        top_n=8
    )
    return [kw[0] for kw in keywords]


# SENTIMENT & INTENT

def analyze_sentiment_and_intent(dialogue):
    patient_lines = [
        line.replace("Patient:", "").strip()
        for line in dialogue.split("\n")
        if line.startswith("Patient:")
    ]

    if not patient_lines:
        return "Neutral", "Unknown"

    text = " ".join(patient_lines)
    MAX_CHARS = 1500   # safe upper bound for DistilBERT
    text = text[:MAX_CHARS]

    sentiment_result = sentiment_model(text)[0]["label"]
    sentiment_map = {
        "NEGATIVE": "Anxious",
        "POSITIVE": "Reassured"
    }
    sentiment = sentiment_map.get(sentiment_result, "Neutral")

    intent_result = intent_model(
        text,
        candidate_labels=[
            "Reporting symptoms",
            "Seeking reassurance",
            "Expressing concern",
            "Expressing relief"
        ]
    )

    intent = intent_result["labels"][0]

    return sentiment, intent


# SOAP NOTE GENERATION

def generate_soap_note(section_text, dialogue):
    subjective = []
    objective = []
    assessment = []
    plan = []

    for line in dialogue.split("\n"):
        if line.startswith("Patient:"):
            subjective.append(line.replace("Patient:", "").strip())
        if line.startswith("Doctor:"):
            objective.append(line.replace("Doctor:", "").strip())

    assessment.append(section_text)

    if "follow" in section_text.lower():
        plan.append("Follow-up as required")
    else:
        plan.append("Continue current management")

    return {
        "Subjective": {
            "Chief_Complaint": subjective[:1],
            "History_of_Present_Illness": " ".join(subjective)
        },
        "Objective": {
            "Clinical_Observations": " ".join(objective)
        },
        "Assessment": {
            "Clinical_Summary": section_text
        },
        "Plan": {
            "Care_Plan": plan
        }
    }


# PIPELINE EXECUTION

def process_record(row):
    medical_entities = extract_medical_entities(row["section_text"])
    keywords = extract_keywords(row["dialogue"])
    sentiment, intent = analyze_sentiment_and_intent(row["dialogue"])
    soap_note = generate_soap_note(row["section_text"], row["dialogue"])

    output = {
        "Patient_ID": row["ID"],
        "Medical_Summary": {
            "Symptoms": medical_entities["Symptoms"],
            "Diagnosis": medical_entities["Diagnosis"],
            "Treatment": medical_entities["Treatment"],
            "Current_Status": "Stable" if "no" in row["dialogue"].lower() else "Under observation",
            "Prognosis": medical_entities["Prognosis"]
        },
        "Keywords": keywords,
        "Sentiment_Analysis": {
            "Sentiment": sentiment,
            "Intent": intent
        },
        "SOAP_Note": soap_note
    }

    return output


# RUN ON DATASET

results = []
for _, row in df.iterrows():  
    results.append(process_record(row))

# SAVE OUTPUT
with open("medical_nlp_output.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("✅ Medical NLP Pipeline completed successfully.")
print("📄 Output saved to medical_nlp_output.json")

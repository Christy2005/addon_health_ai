import pandas as pd
import faiss
import pickle
from sentence_transformers import SentenceTransformer

# -------------------------
# LOAD DATASETS
# -------------------------
patient_df = pd.read_csv("diet.csv")
test_df = pd.read_csv("blood_tests.csv")   # 👈 SECOND CSV ADDED

# -------------------------
# CONVERT PATIENT DATA → TEXT
# -------------------------
def patient_row_to_text(row):
    return f"""
Patient Info:
Age: {row['Age']}
Gender: {row['Gender']}
BMI: {row['BMI']}
Chronic Disease: {row['Chronic_Disease']}
Blood Pressure: {row['Blood_Pressure_Systolic']}/{row['Blood_Pressure_Diastolic']}
Cholesterol: {row['Cholesterol_Level']}
Blood Sugar: {row['Blood_Sugar_Level']}
Dietary Habits: {row['Dietary_Habits']}
Caloric Intake: {row['Caloric_Intake']}
Protein Intake: {row['Protein_Intake']}
Carbs Intake: {row['Carbohydrate_Intake']}
Fat Intake: {row['Fat_Intake']}
Recommended Meal Plan: {row['Recommended_Meal_Plan']}
"""

# -------------------------
# CONVERT BLOOD TEST DATA → TEXT
# -------------------------
def test_row_to_text(row):
    return f"""
Blood Test Reference:
Test Name: {row['Test_Name']}
Normal Range: {row['Low_Threshold']} - {row['High_Threshold']}
Condition: {row['Condition']}
Diet Recommendation: {row['Diet_Recommendation']}
"""

# -------------------------
# CREATE TEXT CHUNKS
# -------------------------
patient_texts = patient_df.apply(patient_row_to_text, axis=1).tolist()
test_texts = test_df.apply(test_row_to_text, axis=1).tolist()

# COMBINE BOTH DATASETS
texts = patient_texts + test_texts

# -------------------------
# EMBEDDINGS
# -------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(texts)

# -------------------------
# FAISS INDEX
# -------------------------
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# -------------------------
# SAVE INDEX + DOCS
# -------------------------
faiss.write_index(index, "rag/diet_index.faiss")

with open("rag/documents.pkl", "wb") as f:
    pickle.dump(texts, f)

print("✅ FAISS index created successfully with BOTH datasets!")
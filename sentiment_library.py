# ======================================
# sentiment_library.py
# Análisis de sentimientos con PySentimiento
# ======================================

import os
import pandas as pd
from pysentimiento import create_analyzer

# -----------------------------
# Configuración
# -----------------------------
INPUT_FILE = "data/youtube_comments_filtered.csv"
OUTPUT_FILE = "results/youtube_predictions_library.csv"

os.makedirs("results", exist_ok=True)

# -----------------------------
# Cargar datos
# -----------------------------
df = pd.read_csv(INPUT_FILE)

if "comment_clean" not in df.columns:
    raise ValueError("No se encontró la columna 'comment_clean' en el archivo de entrada.")

print("Total comentarios cargados:", len(df))

# -----------------------------
# Crear analizador
# -----------------------------
analyzer = create_analyzer(task="sentiment", lang="es")

# -----------------------------
# Aplicar análisis
# -----------------------------
labels = []
scores = []

for text in df["comment_clean"].astype(str):
    result = analyzer.predict(text)
    labels.append(result.output)
    scores.append(result.probas)

# -----------------------------
# Guardar resultados
# -----------------------------
df["lib_sentiment_raw"] = labels
df["lib_scores"] = scores

mapping = {
    "POS": "positivo",
    "NEG": "negativo",
    "NEU": "neutro"
}

df["lib_sentiment_label"] = df["lib_sentiment_raw"].map(mapping)

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

print(f"\nResultados guardados en: {OUTPUT_FILE}")
print("\nDistribución de sentimientos:")
print(df["lib_sentiment_label"].value_counts())
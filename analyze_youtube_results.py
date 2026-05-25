# ==========================================
# analyze_youtube_results.py
# Análisis de resultados en YouTube
# ==========================================

import os
import re
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

# ------------------------------
# Configuración
# ------------------------------
INPUT_FILE = "results/youtube_predictions.csv"
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------
# Cargar resultados
# ------------------------------
df = pd.read_csv(INPUT_FILE)

print("Columnas detectadas:", df.columns.tolist())
print("Total comentarios:", len(df))

# ------------------------------
# Detectar columna de texto
# ------------------------------
text_col = None
for c in ["comment_clean", "comment_text", "text", "comentario"]:
    if c in df.columns:
        text_col = c
        break

if text_col is None:
    raise ValueError("No se encontró columna de texto.")

# ------------------------------
# Distribución de polaridad
# ------------------------------
print("\nDistribución de sentimientos:")
print(df["pred_label"].value_counts())

dist = df["pred_label"].value_counts()
dist_percent = round((dist / len(df)) * 100, 2)

print("\nPorcentajes:")
print(dist_percent)

# ------------------------------
# Longitud de comentarios
# ------------------------------
df["comment_length"] = df[text_col].astype(str).apply(lambda x: len(x.split()))

print("\nEstadísticas de longitud:")
print(df["comment_length"].describe())

# ------------------------------
# Gráfico 1: distribución de polaridad
# ------------------------------
plt.figure(figsize=(6,4))
dist.plot(kind="bar")
plt.title("Distribución de sentimientos en comentarios de YouTube")
plt.xlabel("Sentimiento")
plt.ylabel("Cantidad de comentarios")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "youtube_sentiment_distribution.png"))
plt.show()

# ------------------------------
# Gráfico 2: longitud de comentarios
# ------------------------------
plt.figure(figsize=(8,5))
df["comment_length"].hist(bins=30)
plt.title("Distribución de longitud de comentarios")
plt.xlabel("Número de palabras")
plt.ylabel("Frecuencia")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "youtube_comment_length_distribution.png"))
plt.show()

# ------------------------------
# Función para palabras frecuentes
# ------------------------------
def get_top_words(texts, n=20):
    stopwords_es = {
        "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las",
        "por", "un", "para", "con", "no", "una", "su", "al", "lo", "como",
        "más", "pero", "sus", "le", "ya", "o", "este", "sí", "porque", "esta",
        "entre", "cuando", "muy", "sin", "sobre", "también", "me", "hasta",
        "hay", "donde", "quien", "desde", "todo", "nos", "durante", "todos",
        "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos",
        "e", "esto", "mí", "antes", "algunos", "qué", "unos", "yo", "otro",
        "otras", "otra", "él", "tanto", "esa", "estos", "mucho", "quienes",
        "nada", "muchos", "cual", "poco", "ella", "estar", "estas", "algunas",
        "algo", "nosotros", "mi", "mis", "tú", "te", "ti", "tu", "tus", "ellas",
        "nosotras", "vosotros", "vosotras", "os", "mío", "mía", "míos", "mías",
        "tuyo", "tuya", "tuyos", "tuyas", "es", "son", "ser", "fue", "era",
        "he", "ha", "han", "un", "una", "unos", "unas"
    }

    all_words = []
    for text in texts:
        text = str(text).lower()
        text = re.sub(r"[^a-záéíóúñü\s]", " ", text)
        words = text.split()
        words = [w for w in words if w not in stopwords_es and len(w) > 2]
        all_words.extend(words)

    return Counter(all_words).most_common(n)

# ------------------------------
# Top palabras positivas
# ------------------------------
positive_texts = df[df["pred_label"] == "positivo"][text_col]
negative_texts = df[df["pred_label"] == "negativo"][text_col]

top_positive = get_top_words(positive_texts, n=20)
top_negative = get_top_words(negative_texts, n=20)

print("\nTop 20 palabras en comentarios positivos:")
print(top_positive)

print("\nTop 20 palabras en comentarios negativos:")
print(top_negative)

# Guardar palabras frecuentes
pd.DataFrame(top_positive, columns=["word", "count"]).to_csv(
    os.path.join(OUTPUT_DIR, "top_positive_words.csv"), index=False, encoding="utf-8"
)

pd.DataFrame(top_negative, columns=["word", "count"]).to_csv(
    os.path.join(OUTPUT_DIR, "top_negative_words.csv"), index=False, encoding="utf-8"
)

print("\nArchivos generados correctamente en la carpeta results/")
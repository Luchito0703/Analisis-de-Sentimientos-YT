# Generación de gráficos del proyecto

import os
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from collections import Counter
from wordcloud import WordCloud
from nltk.corpus import stopwords

# Descargar stopwords

nltk.download("stopwords")

stopwords_es = set(stopwords.words("spanish"))

custom_stopwords = {
    "video", "videos", "nate", "chatgpt", "gpt", "ia",
    "inteligencia", "artificial", "chat", "youtube",
    "canal", "tema", "contenido", "xd", "jajaja", "ajaj",
    "bro", "wow", "aja", "ajá",
    "si", "sí", "mas", "más", "que", "del", "por", "una",
    "como", "cómo", "hacer", "puede", "ser", "solo", "ahora",
    "bien", "respuesta", "pregunta", "ejemplo", "información",
    "humano", "persona", "gente", "cosa", "cosas", "forma",
    "palabra", "texto", "dato", "datos", "año", "tiempo",
    "mundo", "idea", "mismo", "misma", "mismo", "claro"
}

all_stopwords = stopwords_es.union(custom_stopwords)

# Configuración

INPUT_FILE = "results/youtube_predictions.csv"
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Cargar datos

df = pd.read_csv(INPUT_FILE)

if "comment_clean" not in df.columns:
    raise ValueError("No se encontró la columna 'comment_clean' en el archivo de entrada.")

if "pred_label" not in df.columns:
    raise ValueError("No se encontró la columna 'pred_label' en el archivo de entrada.")

# 1. Gráfico de polaridad

sentiment_counts = df["pred_label"].value_counts()

plt.figure(figsize=(6, 6))
sentiment_counts.plot(kind="pie", autopct="%1.1f%%", startangle=90)
plt.title("Distribución de sentimientos en comentarios de YouTube")
plt.ylabel("")
plt.savefig(f"{OUTPUT_DIR}/sentiment_pie_chart.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close()

# Función para generar wordcloud

def build_wordcloud(text_series, output_file, title):
    text_series = text_series.dropna()
    text = " ".join(text_series.astype(str))

    wc = WordCloud(
        width=1000,
        height=500,
        background_color="white",
        stopwords=list(all_stopwords),
        collocations=False
    ).generate(text)

    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches="tight", dpi=300)
    plt.show()
    plt.close()

# Función para generar TOP 15 palabras

def plot_top_words(text_series, title, output_file, top_n=15):
    # unir todo el texto
    text_series = text_series.dropna()
    text = " ".join(text_series.astype(str))

    # separar palabras
    words = text.split()

    # eliminar stopwords (doble filtro)
    words = [w for w in words if w not in all_stopwords and len(w) > 3 and not w.isnumeric()]

    # contar frecuencia
    counter = Counter(words)
    most_common = counter.most_common(top_n)

    # separar en listas
    palabras = [w for w, _ in most_common]
    frecuencias = [f for _, f in most_common]

    # gráfico
    plt.figure(figsize=(10,6))
    plt.barh(palabras[::-1], frecuencias[::-1])
    plt.title(title)
    plt.xlabel("Frecuencia")
    plt.ylabel("Palabras")
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches="tight", dpi=300)
    plt.show()
    plt.close()

# 2. Wordcloud positivo

build_wordcloud(
    df[df["pred_label"] == "positivo"]["comment_clean"],
    f"{OUTPUT_DIR}/wordcloud_positive.png",
    "Wordcloud de comentarios positivos"
)


# 3. Wordcloud negativo

build_wordcloud(
    df[df["pred_label"] == "negativo"]["comment_clean"],
    f"{OUTPUT_DIR}/wordcloud_negative.png",
    "Wordcloud de comentarios negativos"
)


# Top palabras positivas
plot_top_words(
    df[df["pred_label"] == "positivo"]["comment_clean"],
    "Top 15 palabras en comentarios positivos",
    f"{OUTPUT_DIR}/top_words_positive.png"
)

# Top palabras negativas

plot_top_words(
    df[df["pred_label"] == "negativo"]["comment_clean"],
    "Top 15 palabras en comentarios negativos",
    f"{OUTPUT_DIR}/top_words_negative.png"
)

print("Gráficos generados correctamente en la carpeta results/")
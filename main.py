# Proyecto de análisis de sentimientos

# 1. Librerías
import os
import re
import pandas as pd
import unicodedata
import joblib
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from nltk.corpus import stopwords

nltk.download("stopwords")

stopwords_es = set(stopwords.words("spanish"))

#Se define un conjunto de stopwords personalizado para mejorar el rendimiento del modelo en base a las graficas generadas en el análisis.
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
    "mundo", "idea", "mismo", "misma", "mismo", "claro", "hace",
    "mejor","dice","menos","luego","parece","hola","bueno","cerebro","cosas","dice","mas"
}
 
all_stopwords = stopwords_es.union(custom_stopwords)



# 2. Configuración general

DATA_DIR = "data"
RESULTS_DIR = "results"
MODELS_DIR = "models"

# Archivos de entrada
IMDB_SOURCE_FILE = os.path.join(DATA_DIR, "IMDB Dataset.csv")
YOUTUBE_SOURCE_FILE = os.path.join(DATA_DIR, "youtube_comments.csv")

# Archivos generados
IMDB_CLEAN_FILE = os.path.join(DATA_DIR, "dataset_entrenamiento_es.csv")
YOUTUBE_CLEAN_FILE = os.path.join(DATA_DIR, "youtube_comments_clean.csv")
YOUTUBE_FILTERED_FILE = os.path.join(DATA_DIR, "youtube_comments_filtered.csv")

MODEL_COMPARISON_FILE = os.path.join(RESULTS_DIR, "model_comparison.csv")
YOUTUBE_PREDICTIONS_FILE = os.path.join(RESULTS_DIR, "youtube_predictions.csv")
BEST_MODEL_FILE = os.path.join(MODELS_DIR, "best_model.pkl")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# 3. Funciones auxiliares

def remove_emojis(text):
    """
    En este apartado se eliminan emojis y símbolos gráficos.
    """
    return "".join(
        c for c in text
        if unicodedata.category(c) != "So"
    )

def clean_text(text):
    """
    Limpieza básica del texto:
    - pasa a minúsculas
    - elimina links
    - elimina menciones
    - elimina hashtags
    - elimina emojis
    - elimina caracteres especiales
    - limpia espacios
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)   # links
    text = re.sub(r"@\w+", " ", text)             # menciones
    text = re.sub(r"#\w+", " ", text)             # hashtags
    text = remove_emojis(text)                    # emojis
    text = re.sub(r"[^a-záéíóúñü\s]", " ", text)  # deja solo letras y espacios
    text = re.sub(r"\s+", " ", text).strip()      # espacios limpios
    return text

# 4. Preparar dataset de entrenamiento

def prepare_training_dataset():
    print("\n[1/5] Preparando dataset de entrenamiento...")

    df = pd.read_csv(IMDB_SOURCE_FILE)

    # Nos quedamos solo con los comentarios en español
    df = df[["review_es", "sentimiento"]].copy()

    # Convertir etiquetas a numéricas
    df["sentimiento"] = df["sentimiento"].map({
        "positivo": 1,
        "negativo": 0
    })

    # Eliminar nulos
    df = df.dropna()

    # Guardar dataset limpio
    df.to_csv(IMDB_CLEAN_FILE, index=False, encoding="utf-8")

    print(f"Dataset de entrenamiento guardado en: {IMDB_CLEAN_FILE}")
    print(f"Total registros: {len(df)}")
    print(df["sentimiento"].value_counts())

    return df

# 5. Preparar comentarios de YouTube

def prepare_youtube_comments(min_chars=25):
    print("\n[2/5] Preparando comentarios de YouTube...")

    df = pd.read_csv(YOUTUBE_SOURCE_FILE)

    # Detectar columna de texto
    text_col = None
    for c in ["comment_clean", "comment_text", "text", "comentario"]:
        if c in df.columns:
            text_col = c
            break

    if text_col is None:
        raise ValueError(f"No se encontró columna de texto en {YOUTUBE_SOURCE_FILE}")

    # Crear columna limpia
    df["comment_clean"] = df[text_col].apply(clean_text)
    # eliminar comentarios vacíos luego de limpieza
    df = df[df["comment_clean"].str.strip() != ""]

    # filtrar comentarios demasiado cortos
    df_filtered = df[df["comment_clean"].str.len() >= min_chars].copy()

    # Guardar comentarios limpios
    df.to_csv(YOUTUBE_CLEAN_FILE, index=False, encoding="utf-8")

    # Filtrar comentarios cortos
    df_filtered = df[df["comment_clean"].str.len() >= min_chars].copy()
    df_filtered.to_csv(YOUTUBE_FILTERED_FILE, index=False, encoding="utf-8")

    print(f"Comentarios originales: {len(df)}")
    print(f"Comentarios después del filtro: {len(df_filtered)}")
    print(f"Archivo limpio guardado en: {YOUTUBE_CLEAN_FILE}")
    print(f"Archivo filtrado guardado en: {YOUTUBE_FILTERED_FILE}")

    return df_filtered

# 6. Entrenar y evaluar modelos

def train_and_evaluate_models(df_train):
    print("\n[3/5] Entrenando modelos...")

    X = df_train["review_es"]
    y = df_train["sentimiento"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    #Si se desea agregar más modelos, se pueden incluir en este diccionario.
    models = {
        "Naive_Bayes": MultinomialNB(),
        "Logistic_Regression": LogisticRegression(max_iter=1000),
        "SVM": LinearSVC(),
        "Random_Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    }

    results = []
    best_model = None
    best_name = None
    best_f1 = 0

    for name, model in models.items():
        print(f"Entrenando: {name}")

        stopwords_es = stopwords.words("spanish")
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=30000,
                ngram_range=(1,3),
                min_df=2,
                max_df=0.9,
                stop_words=list(all_stopwords)
            )),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        results.append({
            "model": name,
            "accuracy": acc,
            "f1_weighted": f1
        })

        print(f"Accuracy: {acc:.4f}")
        print(f"F1: {f1:.4f}")
        print(classification_report(y_test, y_pred))

        if f1 > best_f1:
            best_f1 = f1
            best_model = pipeline
            best_name = name

    # Guardar comparación
    results_df = pd.DataFrame(results)
    results_df.to_csv(MODEL_COMPARISON_FILE, index=False, encoding="utf-8")

    # Guardar mejor modelo
    joblib.dump(best_model, BEST_MODEL_FILE)

    print(f"\\nMejor modelo: {best_name}")
    print(f"Comparación guardada en: {MODEL_COMPARISON_FILE}")
    print(f"Modelo guardado en: {BEST_MODEL_FILE}")

    return best_model



# 7. Aplicar modelo a YouTube

def predict_youtube_comments(model, df_youtube):
    print("\n[4/5] Generando predicciones para YouTube...")

    df_youtube["pred_sentiment"] = model.predict(df_youtube["comment_clean"])
    df_youtube["pred_label"] = df_youtube["pred_sentiment"].map({
        1: "positivo",
        0: "negativo"
    })

    df_youtube.to_csv(YOUTUBE_PREDICTIONS_FILE, index=False, encoding="utf-8")

    print(f"Predicciones guardadas en: {YOUTUBE_PREDICTIONS_FILE}")
    print(df_youtube["pred_label"].value_counts())

    return df_youtube

# 8. Main

def main():
    print("Pipeline iniciado correctamente.")

    df_train = prepare_training_dataset()
    df_youtube = prepare_youtube_comments(min_chars=25)
    best_model = train_and_evaluate_models(df_train)
    predict_youtube_comments(best_model, df_youtube)

    print("\n[5/5] Pipeline finalizado correctamente.")

if __name__ == "__main__":
    main()
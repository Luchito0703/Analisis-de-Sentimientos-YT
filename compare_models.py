import pandas as pd

# cargar archivos
df_ml = pd.read_csv("results/youtube_predictions.csv")
df_lib = pd.read_csv("results/youtube_predictions_library.csv")

# unir datasets
df = df_ml.copy()
df["lib_sentiment"] = df_lib["lib_sentiment_label"]

# -----------------------------
# 1. Comparación general
# -----------------------------
print("\nDistribución modelo supervisado:")
print(df["pred_label"].value_counts())

print("\nDistribución PySentimiento:")
print(df["lib_sentiment"].value_counts())

# -----------------------------
# 2. Comparación cruzada
# -----------------------------
comparison = pd.crosstab(df["pred_label"], df["lib_sentiment"])

print("\nComparación cruzada:")
print(comparison)

# guardar
comparison.to_csv("results/model_comparison_detailed.csv")

print("\nArchivo guardado en results/model_comparison_detailed.csv")
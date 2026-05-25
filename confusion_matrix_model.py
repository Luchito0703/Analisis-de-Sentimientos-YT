# Generar matriz de confusión del modelo


import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

# Archivos


DATASET_FILE = "data/dataset_entrenamiento_es.csv"
MODEL_FILE = "models/best_model.pkl"

# Cargar dataset

df = pd.read_csv(DATASET_FILE)

X = df["review_es"]
y = df["sentimiento"]

# División entrenamiento/prueba

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Cargar modelo

model = joblib.load(MODEL_FILE)

# Predicciones

y_pred = model.predict(X_test)

# Matriz de confusión

cm = confusion_matrix(y_test, y_pred)

print("Matriz de confusión:")
print(cm)

# Gráfico de matriz de confusión

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negativo", "Positivo"],
    yticklabels=["Negativo", "Positivo"]
)

plt.title("Matriz de confusión del modelo")
plt.xlabel("Predicción")
plt.ylabel("Valor real")

plt.tight_layout()

plt.savefig("results/confusion_matrix_model.png")

plt.show()

print("Matriz guardada en results/confusion_matrix_model.png")
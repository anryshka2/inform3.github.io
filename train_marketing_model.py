import requests
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

HOST = "http://localhost:8080"  # твой TEI

def embed_batch(texts, host=HOST):
    resp = requests.post(
        f"{host}/embed",
        json={"inputs": texts},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    return np.array(data["embeddings"], dtype="float32")

# 1. Загружаем датасет
df = pd.read_csv("leads.csv")  # колонки: text, segment
texts = df["text"].tolist()
y = df["segment"].astype(str).values

# 2. Считаем эмбеддинги батчами
batch_size = 64
emb_list = []

for i in range(0, len(texts), batch_size):
    batch = texts[i : i + batch_size]
    emb = embed_batch(batch)
    emb_list.append(emb)
    print(f"Обработано {i + len(batch)} / {len(texts)}")

X = np.vstack(emb_list)

# 3. Делим на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Обучаем простую модель
clf = LogisticRegression(max_iter=2000, n_jobs=-1)
clf.fit(X_train, y_train)

# 5. Оцениваем качество
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, digits=4))

# 6. Сохраняем модель
joblib.dump(clf, "segment_model.joblib")
np.save("segment_embeddings_dim.npy", np.array([X.shape[1]], dtype=np.int32))

print("Модель сохранена в segment_model.joblib")

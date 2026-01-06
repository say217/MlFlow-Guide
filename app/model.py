import mlflow
import mlflow.sklearn
import pandas as pd
from app.config import MLFLOW_TRACKING_URI, MODEL_NAME, MODEL_VERSION

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

model = mlflow.sklearn.load_model(
    f"models:/{MODEL_NAME}/{MODEL_VERSION}"
)

def predict_from_excel(file):
    df = pd.read_excel(file)

    preds = model.predict(df)
    probs = model.predict_proba(df)
    classes = model.classes_
    LABEL_MAP = {0: "Low Risk", 1: "High Risk"}

   
    results = []
    for i, row in df.iterrows():
        results.append({
            "input": row.to_dict(),
            "prediction": LABEL_MAP.get(int(preds[i]), int(preds[i])),
            "probabilities": {
                str(cls): float(prob)
                for cls, prob in zip(classes, probs[i])
            }
        })

    return results

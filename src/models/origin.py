from typing import Any

TOP_N = 5  # origins shown on the website

class OriginClassifier:
    def __init__(self, pipeline: Any):
        self.pipeline = pipeline
        self.classes = [str(c) for c in pipeline.classes_]

    def predict(self, clean: str, n: int = TOP_N) -> dict[str, Any]:
        probs = self.pipeline.predict_proba([clean])[0]
        order = probs.argsort()[::-1]
        return {
            "origin": self.classes[order[0]],
            "scores": [{"origin": self.classes[i], "score": round(float(probs[i]), 4)} for i in order[:n]],
        }

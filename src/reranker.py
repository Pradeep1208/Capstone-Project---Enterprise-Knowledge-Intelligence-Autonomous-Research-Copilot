"""Cross-encoder reranker (query + passage -> relevance score).

Uses fastembed's ONNX port of `cross-encoder/ms-marco-MiniLM-L-6-v2`
(Apache-2.0, trained on MS MARCO passage ranking). Raw scores are logits;
`sigmoid` maps them to 0..1 so the corrective-RAG step can apply a threshold.
If the model cannot be loaded the reranker reports `available = False` and the
pipeline simply skips this stage.
"""
from __future__ import annotations

import logging
import math

log = logging.getLogger(__name__)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


class Reranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=model_name)
            list(self._model.rerank("warm up", ["warm up passage"]))
        except Exception as exc:
            log.warning("Reranker unavailable (%s)", exc)
            self._model = None

    @property
    def available(self) -> bool:
        return self._model is not None

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not self.available or not passages:
            return [0.0] * len(passages)
        # cross-encoders have a 512-token window; trim long passages
        trimmed = [p[:2000] for p in passages]
        return [float(s) for s in self._model.rerank(query, trimmed, batch_size=16)]

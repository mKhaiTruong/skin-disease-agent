import json
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from agent.config import ConfigurationManager
from agent.nodes.rag_node import RagNode
from agent.nodes.recommendation_node import RecommendNode

DISEASE_DISTINCTIVE_TERM = {
    "Eczema": "chàm",
    "Warts, Molluscum & Viral Infections": "mụn cóc",
    "Melanoma": "hắc tố",
    "Atopic Dermatitis": "viêm da cơ địa",
    "Basal Cell Carcinoma (BCC)": "tế bào đáy",
    "Melanocytic Nevi (NV)": "nốt ruồi",
    "Benign Keratosis-like Lesions (BKL)": "dày sừng",
    "Psoriasis & Lichen Planus": "vảy nến",
    "Seborrheic Keratoses & Benign Tumors": "tiết bã",
    "Tinea, Ringworm & Fungal Infections": "nấm sợi",
}

class RagEvaluationPipeline:
    def __init__(self):
        config_manager = ConfigurationManager()
        self.rag_node       = RagNode(config=config_manager.get_rag_config())
        self.recommend_node = RecommendNode()
        self.embedding       = self.rag_node.vectorstore.embeddings

    def eval_retrieval(self, disease: str) -> dict:
        rag_out = self.rag_node.run({"disease": disease})
        context = (rag_out.get("rag_context") or "").lower()
        term    = DISEASE_DISTINCTIVE_TERM.get(disease, disease).lower()
        return {"disease": disease, "hit": term in context, "context": context}

    def eval_faithfulness(self, disease: str, context: str) -> float:
        if not context.strip():
            return None
        rec_out = self.recommend_node.run({"disease": disease, "confidence": 0.9, "rag_context": context})
        answer  = " ".join(
            rec_out["recommendation"]["recommendations"]
            + rec_out["recommendation"]["next_steps"]
            + rec_out["recommendation"]["tips"]
        )
        vecs = self.embedding.embed_documents([answer, context])
        return float(cosine_similarity([vecs[0]], [vecs[1]])[0][0])

    def run(self, diseases: list[str]) -> pd.DataFrame:
        records = []
        for disease in diseases:
            retrieval = self.eval_retrieval(disease)
            faithfulness = self.eval_faithfulness(disease, retrieval["context"])
            records.append({
                "disease": disease,
                "retrieval_hit": retrieval["hit"],
                "faithfulness_score": faithfulness,
            })
        return pd.DataFrame(records)
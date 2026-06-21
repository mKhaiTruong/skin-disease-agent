import httpx
from agent import VisionConfig, AgentState
from agent.utils.prediction_logger import PredictionLogger

class VisionNode:
    def __init__(self, config: VisionConfig, pred_logger: PredictionLogger):
        self.config = config
        self.pred_logger = pred_logger
        
    def run(self, state: AgentState) -> AgentState:
        
        with open(state["image_path"], "rb") as f:
            resp = httpx.post(
                self.config.api_url,
                files={"file": f},
                timeout=30.0,
            )
            
        resp.raise_for_status()
        result = resp.json()
        
        disease      = result["disease"]
        confidence   = result["confidence"]
        needs_review = confidence < self.config.conf_threshold

        log_id = self.pred_logger.log_prediction(state["image_path"], disease, confidence, needs_review)

        return {**state, 
                "disease": disease, 
                "confidence": confidence, 
                "needs_review": needs_review, 
                "log_id": log_id}
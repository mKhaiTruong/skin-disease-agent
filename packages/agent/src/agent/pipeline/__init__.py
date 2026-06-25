import uuid
from langgraph.types import Command

from agent.config import ConfigurationManager
from agent.graph import build_chat_graph
from agent.utils.prediction_logger import PredictionLogger

from agent.nodes.rag_node import RagNode
from agent.nodes.vision_node import VisionNode
from agent.nodes.recommendation_node import RecommendNode


class SkinDiseaseAgentPipeline:
    def __init__(self):
        self._prep()

    def _prep(self):
        config_manager  = ConfigurationManager()
        recommend_node  = RecommendNode()
        rag_node        = RagNode(config=config_manager.get_rag_config())
        vision_config   = config_manager.get_vision_config()
        pred_logger     = PredictionLogger(config_manager.get_postgres_config())
        vision_node     = VisionNode(config=vision_config, pred_logger=pred_logger)
        followup_node   = FollowupNode()
        self.app        = build_chat_graph(vision_node, rag_node, recommend_node, followup_node)

    def run(self, image_path: str) -> tuple[dict, str]:
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        result = self.app.invoke({"image_path": image_path}, config=config)
        return result, thread_id

    def resume(self, thread_id: str, decision: dict) -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        return self.app.invoke(Command(resume=decision), config=config)
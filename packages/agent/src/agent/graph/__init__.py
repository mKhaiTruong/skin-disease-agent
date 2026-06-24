from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.memory import MemorySaver

from agent import AgentState
from agent.nodes.rag_node import RagNode
from agent.nodes.vision_node import VisionNode
from agent.nodes.recommendation_node import RecommendNode
from agent.nodes.followup_node import FollowupNode


def hitl_node_run(state: AgentState) -> AgentState:
    decision = interrupt({
        "type":        "low_confidence_review",
        "disease":     state["disease"],
        "confidence":  state["confidence"],
        "image_path":  state["image_path"],
        "log_id":      state["log_id"],
    })
    
    if decision.get("action") == "override":
        return {**state, "disease": decision["disease"], "needs_review": False}

    return {**state, "needs_review": False}

def route_after_vision(state: AgentState) -> str:
    return "hitl_review" if state.get("needs_review") else "rag"

def build_graph(
        vision_node: VisionNode, 
        rag_node: RagNode, 
        recommend_node: RecommendNode, 
        followup_node: FollowupNode,):
    graph = StateGraph(AgentState)

    graph.add_node("vision",   vision_node.run)
    graph.add_node("rag",      rag_node.run)
    graph.add_node("recommend", recommend_node.run)
    graph.add_node("hitl_review", hitl_node_run)
    graph.add_node("followup", followup_node.run)

    # Entry routing
    graph.add_conditional_edges(START, 
        lambda s: "followup" if s.get("is_followup") else "vision",
        {"vision": "vision", "followup": "followup"}
    )

    graph.add_conditional_edges("vision", route_after_vision, {
        "rag": "rag",
        "hitl_review": "hitl_review",
    })
    graph.add_edge("rag",         "recommend")
    graph.add_edge("recommend",   END)
    graph.add_edge("hitl_review", "rag")
    graph.add_edge("followup",    END)

    return graph.compile(checkpointer=MemorySaver())
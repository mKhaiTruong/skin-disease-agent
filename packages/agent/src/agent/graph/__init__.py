import sqlite3
 
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.sqlite import SqliteSaver
 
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
 
 
# ---------------------------------------------------------------------------
# Web app graph: vision -> rag -> recommend (+ hitl, + followup), with
# checkpoint persistence so /thread_id keeps conversational context across
# HTTP requests, even if the process restarts (HF Space sleep/restart).
# ---------------------------------------------------------------------------
def build_chat_graph(
        vision_node: VisionNode,
        rag_node: RagNode,
        recommend_node: RecommendNode,
        followup_node: FollowupNode,
        db_path: str = "checkpoint.db",
):
    graph = StateGraph(AgentState)
 
    graph.add_node("vision",      vision_node.run)
    graph.add_node("rag",         rag_node.run)
    graph.add_node("recommend",   recommend_node.run)
    graph.add_node("hitl_review", hitl_node_run)
    graph.add_node("followup",    followup_node.run)
 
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
 
    # check_same_thread=False: SqliteSaver may be touched by different
    # threads in something like a FastAPI app with multiple request workers
    # inside the same process.
    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
 
    return graph.compile(checkpointer=checkpointer)
 
 
# ---------------------------------------------------------------------------
# Edge-device graph: vision -> rag -> recommend only. One-shot per camera
# capture, no follow-up, no thread memory needed -> no checkpointer at all.
# ---------------------------------------------------------------------------
def build_edge_graph(
        vision_node: VisionNode,
        rag_node: RagNode,
        recommend_node: RecommendNode,
):
    graph = StateGraph(AgentState)
 
    graph.add_node("vision",      vision_node.run)
    graph.add_node("rag",         rag_node.run)
    graph.add_node("recommend",   recommend_node.run)
    graph.add_node("hitl_review", hitl_node_run)
 
    graph.add_edge(START, "vision")
    graph.add_conditional_edges("vision", route_after_vision, {
        "rag": "rag",
        "hitl_review": "hitl_review",
    })
    graph.add_edge("rag",         "recommend")
    graph.add_edge("recommend",   END)
    graph.add_edge("hitl_review", "rag")
 
    return graph.compile()  # no checkpointer -> nothing persisted, ever
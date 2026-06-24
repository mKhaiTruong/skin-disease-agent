from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from agent import AgentState

class FollowupNode:
    def __init__(self, model_name: str = "claude-haiku-4-5-20251001"):
        self.llm = ChatAnthropic(model=model_name)
        
    def run(self, state: AgentState) -> AgentState:
        disease    = state.get("disease")
        confidence = state.get("confidence")
        rag        = state.get("rag_context", "")
        
        system = SystemMessage(content=(
            "You are a professional dermatologist AI assistant. "
            "Always respond in Vietnamese. "
            "Always recommend consulting a licensed dermatologist.\n\n"
            + (f"Previous diagnosis: {disease} (confidence: {confidence*100:.1f}%)\n" if disease else "")
            + (f"Medical reference:\n{rag}" if rag else "")
        ))
        
        response = self.llm.invoke([system, *state["messages"]])
        return {**state, "reply": response.content}
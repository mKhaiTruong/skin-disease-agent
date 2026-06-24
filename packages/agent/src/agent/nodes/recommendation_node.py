from dotenv import load_dotenv
load_dotenv()
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate

from agent import RecommendationSchema, AgentState

SYSTEM_PROMPT = (
    "You are a professional dermatologist AI assistant. "
    "Always respond in Vietnamese. "
    "Always recommend consulting a licensed dermatologist."
)

class RecommendNode:
    def __init__(self, model_name: str = "claude-haiku-4-5-20251001"):
        self.llm = ChatAnthropic(model=model_name).with_structured_output(RecommendationSchema)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "Detected condition: {disease}\nConfidence: {confidence}%{context_block}\nProvide recommendations."),
        ])
        self.chain = self.prompt | self.llm

    def run(self, state: AgentState) -> AgentState:
        context_block = f"\n\nMedical reference:\n{state['rag_context']}" if state.get("rag_context") else ""
        confidence = state.get("confidence")
        confidence_str = f"{confidence*100:.1f}" if confidence is not None else "N/A"

        result: RecommendationSchema = self.chain.invoke({
            "disease":       state.get("disease", "Unknown"),
            "confidence":    confidence_str,
            "context_block": context_block,
        })

        return {**state, "recommendation": result.model_dump(), "image_path": None, "image_bytes": b""}
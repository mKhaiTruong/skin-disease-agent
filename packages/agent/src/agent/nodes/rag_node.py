from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from core.logger import logger
from agent import RagConfig, AgentState

class RagNode:
    def __init__(self, config: RagConfig):
        self.config = config
        embedding   = HuggingFaceEmbeddings(model_name=config.embedding_model)
        vectorstore = Chroma(persist_directory=str(config.chroma_dir), embedding_function=embedding)
        self.retriever = vectorstore.as_retriever(search_kwargs={"k": config.top_k})

    def run(self, state: AgentState) -> AgentState:
        disease = state.get("disease")
        if not disease:
            logger.warning("RagNode skipped: disease is None/empty in state")
            return {**state, "rag_context": None}

        query   = f"{disease} symptoms treatment causes"
        docs    = self.retriever.invoke(query)
        context = "\n\n".join(doc.page_content for doc in docs)

        if not docs:
            logger.warning(f"No RAG context found for disease: {disease}")

        return {**state, "rag_context": context}
from dotenv import load_dotenv
load_dotenv()
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from core.logger import logger
from agent import RagConfig, AgentState


class RagNode:
    def __init__(self, config: RagConfig):
        self.config = config
        embedding = GoogleGenerativeAIEmbeddings(model=config.embedding_model)
        
        self.vectorstore = Chroma(persist_directory=str(config.chroma_dir), embedding_function=embedding)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": config.top_k})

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
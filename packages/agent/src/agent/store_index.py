from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

from core.logger import logger
from agent import RagConfig
from agent.config import ConfigurationManager

class RagIngestor:
    def __init__(self, config: RagConfig):
        self.config = config
        self.embedding = HuggingFaceEmbeddings(model_name=config.embedding_model)
        
    def ingest(self):
        logger.info(f"Loading PDF: {self.config.pdf_path}")
        loader = PyPDFLoader(str(self.config.pdf_path))
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} pages")
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        chunks = splitter.split_documents(documents)
        logger.info(f"Split into {len(chunks)} chunks")
        
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding,
            persist_directory=str(self.config.chroma_dir),
        )
        logger.info(f"Persisted vector store to {self.config.chroma_dir}")
        return vectorstore

if __name__ == "__main__":
    try:
        cfg_manager = ConfigurationManager()
        rag_config  = cfg_manager.get_rag_config()
        ingestor    = RagIngestor(rag_config)
        vectorstore = ingestor.ingest()
    except Exception as e:
        raise e
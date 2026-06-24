import boto3
import zipfile
import os, json, time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from core.logger import logger
from agent import RagConfig
from agent.config import ConfigurationManager

class RagIngestor:
    def __init__(self, config: RagConfig):
        self.config = config
        self.embedding = GoogleGenerativeAIEmbeddings(model=config.embedding_model)
        
    def ingest(self):
        loader = PyPDFLoader(str(self.config.pdf_path))
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} pages")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        chunks = splitter.split_documents(documents)
        logger.info(f"Split into {len(chunks)} chunks")
        
        BATCH_SIZE = 50
        vectorstore = None

        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            logger.info(f"Embedding batch {i//BATCH_SIZE + 1}/{(len(chunks)-1)//BATCH_SIZE + 1}")

            while True:
                try:
                    if vectorstore is None:
                        vectorstore = Chroma.from_documents(
                            documents=batch,
                            embedding=self.embedding,
                            persist_directory=str(self.config.chroma_dir),
                        )
                    else:
                        vectorstore.add_documents(batch)
                    break
                except Exception as e:
                    if '429' in str(e):
                        logger.warning("Rate limited, waiting 60s...")
                        time.sleep(60)
                    else:
                        raise e

            time.sleep(12)

        logger.info(f"Persisted vector store to {self.config.chroma_dir}")
        return vectorstore

    def push_to_s3(self, bucket: str, s3_key: str):
        chroma_dir = self.config.chroma_dir
        zip_path = chroma_dir.parent / "chroma_db.zip"
        
        logger.info(f"Zipping {chroma_dir}...")
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for file in chroma_dir.rglob('*'):
                zf.write(file, file.relative_to(chroma_dir.parent))
        
        logger.info(f"Uploading to s3://{bucket}/{s3_key}...")
        s3 = boto3.client('s3')
        s3.upload_file(str(zip_path), bucket, s3_key)
        logger.info("Upload done!")
        zip_path.unlink()

CHECKPOINT_FILE = ".pipeline_checkpoint.json"
def load_checkpoint() -> dict:
    if Path(CHECKPOINT_FILE).exists():
        return json.loads(Path(CHECKPOINT_FILE).read_text())
    return {}

def save_checkpoint(key: str, value: bool):
    ckpt = load_checkpoint()
    ckpt[key] = value
    Path(CHECKPOINT_FILE).write_text(json.dumps(ckpt))

if __name__ == "__main__":
    ckpt = load_checkpoint()
    cfg_manager = ConfigurationManager()
    rag_config  = cfg_manager.get_rag_config()
    
    if not ckpt.get("ingested"):
        try: 
            ingestor = RagIngestor(rag_config)
            ingestor.ingest()
            save_checkpoint("ingested", True)
            logger.info("✅ Ingest done")
        except Exception as e:
            logger.error(f"❌ Ingest failed: {e}")
            raise
    
    if not ckpt.get("pushed"):
        try: 
            ingestor = RagIngestor(rag_config)
            ingestor.push_to_s3(
                bucket=os.getenv("S3_BUCKET"),
                s3_key=os.getenv("S3_CHROMA_KEY"),
            )
            save_checkpoint("pushed", True)
            logger.info("✅ S3 push done")
        except Exception as e:
            logger.error(f"❌ S3 push failed: {e}")
            raise
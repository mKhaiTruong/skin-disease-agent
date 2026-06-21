import os
from pathlib import Path
from core.constants import *
from core import read_yaml, create_directories

from agent import PostgresConfig, VisionConfig, RagConfig

class ConfigurationManager:
    def __init__(self, 
                 config_filepath=CONFIG_FILE_PATH, 
                 params_filepath=PARAMS_FILE_PATH):
        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)
        create_directories([self.config.artifacts_root])
        
    def get_postgres_config(self) -> PostgresConfig:
        return PostgresConfig(
            host     = os.getenv("POSTGRES_HOST"),
            port     = os.getenv("POSTGRES_PORT"),
            user     = os.getenv("POSTGRES_USER"),
            password = os.getenv("POSTGRES_PASSWORD"),
            dbname   = os.getenv("POSTGRES_DB"),
        )

    def get_vision_config(self) -> VisionConfig:
        config = self.config.vision_config
        return VisionConfig(
            api_url        = config.api_url,           
            conf_threshold = self.params.vision_params.confidence_threshold,
        )
    
    def get_rag_config(self) -> RagConfig:
        config = self.config.rag_config
        params = self.params.rag_params

        return RagConfig(
            pdf_path        = Path(config.pdf_path),
            chroma_dir      = Path(config.chroma_dir),
            embedding_model = params.embedding_model,
            chunk_size      = params.chunk_size,
            chunk_overlap   = params.chunk_overlap,
            top_k           = params.top_k,
        )
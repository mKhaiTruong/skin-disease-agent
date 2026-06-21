import psycopg2
from core.logger import logger

from agent import PostgresConfig

class PredictionLogger:
    def __init__(self, config: PostgresConfig):
        self.config = config
        self._init_db()
        
    def _init_db(self):
        conn = self._get_connection()
        cur  = conn.cursor()
        cur.execute(""" 
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id SERIAL PRIMARY KEY,
                timestamp TIMESTAMP DEFAULT NOW(),
                image_path TEXT,
                predicted_disease TEXT,
                confidence REAL,
                needs_review BOOLEAN,
                doctor_reviewed BOOLEAN DEFAULT FALSE,
                doctor_feedback TEXT
            )   
        """)
        conn.commit(); cur.close(); conn.close()
        
    def _get_connection(self):
        return psycopg2.connect(
            host     = self.config.host,
            port     = self.config.port,
            user     = self.config.user,
            password = self.config.password,
            dbname   = self.config.dbname
        )
    
    def log_prediction(self, 
                       image_path: str, disease: str, 
                       confidence: float, needs_review: bool):
        
        conn = self._get_connection()
        cur  = conn.cursor()
        cur.execute(
            "INSERT INTO prediction_logs (image_path, predicted_disease, confidence, needs_review) VALUES (%s, %s, %s, %s) RETURNING id",
            (image_path, disease, confidence, needs_review)
        )
        log_id = cur.fetchone()[0]
        
        conn.commit(); cur.close(); conn.close()
        logger.info(f"Logged prediction id={log_id}: {disease} ({confidence:.2%})")
        return log_id
    
    def update_doctor_feedback(self, log_id: int, feedback: str):
        conn = self._get_connection()
        cur  = conn.cursor()
        cur.execute(
            "UPDATE prediction_logs SET doctor_reviewed = TRUE, doctor_feedback = %s WHERE id = %s",
            (feedback, log_id)
        )
        conn.commit(); cur.close(); conn.close()
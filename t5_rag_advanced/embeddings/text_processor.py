from enum import StrEnum

import psycopg2
from psycopg2.extras import RealDictCursor

from t5_rag_advanced.embeddings.embeddings_client import EmbeddingsClient
from t5_rag_advanced.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: EmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    #TODO:
    # provide method `process_text_file` that will:
    #   - apply file name, chunk size, overlap, dimensions and bool of the table should be truncated
    #   - truncate table with vectors if needed
    #   - load content from file and generate chunks (in `utils.text` present `chunk_text` that will help do that)
    #   - generate embeddings from chunks
    #   - save (insert) embeddings and chunks to DB
    #       hint 1: embeddings should be saved as string list
    #       hint 2: embeddings string list should be casted to vector ({embeddings}::vector)

    def process_text_file(self, 
                          file_name: str, 
                          chunk_size: int, 
                          overlap: int = 40, 
                          dimensions: int = 1536, 
                          trancate_table: bool = False):
        if chunk_size < 10:
            raise ValueError("chunk_size must be at least 10")
        if overlap < 0:
            raise ValueError("overlap must be at least 0")
        if overlap >= chunk_size:
            raise ValueError("overlap should be lower than chunkSize")
        
        connection = self._get_connection()
        if trancate_table:
            with connection as conn:
                with conn.cursor() as cur:
                    cur.execute("TRUNCATE vectors")

        with open(file_name, encoding="utf-8") as f:
            file_content = f.read()
        chunks = chunk_text(file_content, chunk_size, overlap)
        embeddings = self.embeddings_client.get_embeddings(chunks, dimensions)
        for i in range(len(chunks)):
            with connection as conn:
                with conn.cursor() as cur:
                    embedding = f"[{",".join(map(str,embeddings.get(i)))}]"
                    cur.execute("INSERT INTO vectors (document_name, text, embedding) " \
                                "VALUES (%s, %s, %s::vector)", (file_name, chunks[i], embedding))
                
        
    #TODO:
    # provide method `search` that will:
    #   - apply search mode, user request, top k for search, min score threshold and dimensions
    #   - generate embeddings from user request
    #   - search in DB relevant context
    #     hint 1: to search it in DB you need to create just regular select query
    #     hint 2: Euclidean distance `<->`, Cosine distance `<=>`
    #     hint 3: You need to extract `text` from `vectors` table
    #     hint 4: You need to filter distance in WHERE clause
    #     hint 5: To get top k use `limit`
    def search(self, search_mode: SearchMode, user_request: str, top_k, score_threshold: float, dimensions: int) -> list[str]:
        embedding = self.embeddings_client.get_embeddings(user_request, dimensions)[0]
        vector_string = f"[{",".join(map(str,embedding))}]"
        if search_mode == SearchMode.COSINE_DISTANCE:
            max_distance = 1.0 - score_threshold
        else:
            max_distance = float('inf') if score_threshold == 0 else (1.0 / score_threshold) - 1.0

        connection = self._get_connection()
        retrieved_chunks = []
        mode =  "<=>" if search_mode == SearchMode.COSINE_DISTANCE else "<->"
        query = f"""
                    SELECT text, embedding {mode} %(vector)s::vector as distance
                    FROM vectors
                    WHERE embedding {mode} %(vector)s::vector <= %(score)s
                    ORDER BY distance
                    LIMIT %(top_k)s
                """
        with connection as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    query,
                    {
                        "vector": vector_string,
                        "score": max_distance,
                        "top_k": top_k
                    }
                )
                rows = cur.fetchall()
                for row in rows:
                    if search_mode == SearchMode.COSINE_DISTANCE:
                        similarity = 1.0 - row['distance']
                    else:
                        similarity = 1.0 / (1.0 + row['distance'])

                    print(f"---Similarity score: {similarity:.2f}---")
                    print(f"Data: {row['text']}\n")
                    retrieved_chunks.append(row['text'])
        return retrieved_chunks


# SELECT text, embedding <->  '[0.23, -0.45, 0.67, ..., 0.12]'::vector AS distance
# FROM vectors
# WHERE embedding <->  '[0.23, -0.45, 0.67, ..., 0.12]'::vector <= {score}
# ORDER BY distance
# LIMIT {top_k};

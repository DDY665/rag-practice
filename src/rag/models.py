from dataclasses import dataclass

@dataclass
class Page:
    page_number: int
    text: str

@dataclass
class Chunk:
    chunk_id: int
    page_number: int
    text:str
    
@dataclass
class EmbeddedChunk:
    chunk_id: int
    page_number: int
    text: str
    embedding: list[float]

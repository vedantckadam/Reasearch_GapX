from typing import List, Dict, Any, Tuple
from app.schemas.gap import GapCandidate
from app.services.rag_chunking import RAGChunk

def build_evidence_packet(candidate: GapCandidate, retrieved_chunks: List[Tuple[RAGChunk, float]]) -> Dict[str, Any]:
    """
    Constructs a bounded, structured evidence packet to be sent to Nemotron.
    """
    structured_evidence = []
    for ev in candidate.evidence_references[:8]:
        ev_text = ev.evidence_text
        if isinstance(ev_text, str) and len(ev_text) > 350:
            ev_text = ev_text[:350] + "..."
        structured_evidence.append({
            "type": ev.evidence_type,
            "text": ev_text,
            "year": ev.year,
            "paper_id": ev.paper_id,
            "metadata": ev.evidence_metadata
        })
        
    chunks = []
    source_metadata = []
    
    for chunk, sim in retrieved_chunks[:5]:
        chunk_text = chunk.text
        if isinstance(chunk_text, str) and len(chunk_text) > 600:
            chunk_text = chunk_text[:600] + "..."
        chunks.append({
            "chunk_id": chunk.chunk_id,
            "text": chunk_text,
            "similarity": round(float(sim), 4) if sim is not None else sim
        })
        source_metadata.append({
            "chunk_id": chunk.chunk_id,
            "paper_id": chunk.paper_id,
            "title": chunk.title,
            "year": chunk.year,
            "source_field": chunk.source_field
        })
        
    return {
        "candidate_id": candidate.candidate_id,
        "candidate_signals": {
            "rarity_score": candidate.rarity_score,
            "intersection_score": candidate.intersection_score,
            "temporal_score": candidate.temporal_score,
            "limitation_score": candidate.limitation_score,
            "semantic_support_score": candidate.semantic_support_score,
            "reasoning_signals": candidate.reasoning_signals
        },
        "structured_evidence": structured_evidence,
        "retrieved_chunks": chunks,
        "source_metadata": source_metadata
    }

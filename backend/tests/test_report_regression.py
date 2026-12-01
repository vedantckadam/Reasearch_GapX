import pytest
import os
import sys
import re
import urllib.parse
from datetime import datetime
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app
from app.models.paper_db import (
    SessionLocal, Analysis, PaperDB, TopicAnalysis, Topic,
    LatentDimensionDB, LatentAnalysisSummaryDB,
    TemporalTopicDB, TemporalIntersectionDB,
    GapCandidateDB, GapEvidenceDB, GroundedExplanationDB
)
from app.services.report_generator import (
    generate_json_report,
    generate_pdf_report,
    build_report_filename,
    clean_title_for_display,
    sanitize_pdf_text
)

client = TestClient(app, raise_server_exceptions=True)

@pytest.fixture
def db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def test_latent_dimension_without_energy_ratio_attribute(db_session):
    """
    REGRESSION TEST: LatentDimensionDB in paper_db.py has column 'latent_energy_ratio',
    NOT 'energy_ratio'. Verifies that accessing report generation does not raise
    AttributeError: 'LatentDimensionDB' object has no attribute 'energy_ratio'.
    """
    analysis_id = "test_latent_energy_fix_analysis"
    
    # Verify that the model class does not have 'energy_ratio' column attribute
    assert not hasattr(LatentDimensionDB, "energy_ratio")
    assert hasattr(LatentDimensionDB, "latent_energy_ratio")
    
    analysis = Analysis(id=analysis_id, status="COMPLETED", seed_text="Seed paper on Latent Space SVD")
    ld = LatentDimensionDB(
        id=f"ld_{analysis_id}_0",
        analysis_id=analysis_id,
        dimension_index=0,
        singular_value=2.456,
        squared_singular_value=6.0319,
        latent_energy_ratio=0.5512,
        cumulative_energy=0.5512,
        eigenvalue=6.0319,
        normalized_eigen_contribution=0.5512,
        cumulative_eigen_contribution=0.5512,
        is_low_energy=False
    )
    
    db_session.add_all([analysis, ld])
    db_session.commit()
    
    try:
        # 1. JSON Report must map energy_ratio safely without AttributeError
        json_rep = generate_json_report(db_session, analysis_id)
        assert len(json_rep["latent_dimensions"]) == 1
        ld_json = json_rep["latent_dimensions"][0]
        assert ld_json["idx"] == 0
        assert ld_json["energy_ratio"] == 0.5512
        assert ld_json["latent_energy_ratio"] == 0.5512
        assert ld_json["singular_value"] == 2.456
        assert ld_json["is_low_energy"] is False
        
        # 2. PDF Report must generate successfully
        pdf_bytes = generate_pdf_report(db_session, analysis_id)
        assert isinstance(pdf_bytes, bytes)
        assert pdf_bytes.startswith(b"%PDF-")
        assert len(pdf_bytes) > 1000
        
        # 3. HTTP PDF Endpoint must return 200 with application/pdf
        resp = client.get(f"/api/analysis/{analysis_id}/report/pdf")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/pdf"
        assert resp.content.startswith(b"%PDF-")
    finally:
        db_session.query(LatentDimensionDB).filter(LatentDimensionDB.analysis_id == analysis_id).delete()
        db_session.query(Analysis).filter(Analysis.id == analysis_id).delete()
        db_session.commit()

def test_report_generation_with_missing_optional_fields(db_session):
    """
    Tests report generation resilience when optional fields are None or missing.
    """
    analysis_id = "test_missing_fields_analysis"
    analysis = Analysis(id=analysis_id, status="COMPLETED", seed_text=None)
    
    ta = TopicAnalysis(id="test_ta_missing", analysis_id=analysis_id, num_topics=1, vocabulary_size=None, coherence_score=None)
    t = Topic(id="test_t_missing", topic_analysis_id="test_ta_missing", topic_idx=0, label=None, dominant_papers=None, average_probability=None, corpus_share=None, top_words=None)
    
    # Latent dimension with None values
    ld = LatentDimensionDB(
        id=f"ld_{analysis_id}_0",
        analysis_id=analysis_id,
        dimension_index=0,
        singular_value=None,
        squared_singular_value=None,
        latent_energy_ratio=None,
        cumulative_energy=None,
        eigenvalue=None,
        is_low_energy=None
    )
    
    # Gap candidate with None scores
    cand = GapCandidateDB(
        id="test_c_missing",
        analysis_id=analysis_id,
        candidate_id="cand_missing",
        topic_indices=None,
        topic_labels=None,
        latent_dimension_indices=None,
        rarity_score=None,
        intersection_score=None,
        temporal_score=None,
        limitation_score=None,
        semantic_support_score=None,
        final_gap_score=0.5,
        evidence_count=0,
        confidence_level=None,
        reasoning_signals=None
    )
    
    db_session.add_all([analysis, ta, t, ld, cand])
    db_session.commit()
    
    try:
        # JSON export
        json_rep = generate_json_report(db_session, analysis_id)
        assert json_rep["corpus_size"] == 0
        assert json_rep["topics"][0]["label"] is None
        assert json_rep["latent_dimensions"][0]["singular_value"] is None
        
        # PDF export must not crash
        pdf_bytes = generate_pdf_report(db_session, analysis_id)
        assert pdf_bytes.startswith(b"%PDF-")
    finally:
        db_session.query(GapCandidateDB).filter(GapCandidateDB.analysis_id == analysis_id).delete()
        db_session.query(LatentDimensionDB).filter(LatentDimensionDB.analysis_id == analysis_id).delete()
        db_session.query(Topic).filter(Topic.topic_analysis_id == "test_ta_missing").delete()
        db_session.query(TopicAnalysis).filter(TopicAnalysis.id == "test_ta_missing").delete()
        db_session.query(Analysis).filter(Analysis.id == analysis_id).delete()
        db_session.commit()

def test_report_generation_with_zero_gap_candidates(db_session):
    """
    Tests report generation when an analysis has 0 gap candidates.
    """
    analysis_id = "test_zero_gaps_analysis"
    analysis = Analysis(id=analysis_id, status="COMPLETED", seed_text="Seed paper with no gaps found.")
    db_session.add(analysis)
    db_session.commit()
    
    try:
        json_rep = generate_json_report(db_session, analysis_id)
        assert json_rep["candidate_gap_signals"] == []
        
        pdf_bytes = generate_pdf_report(db_session, analysis_id)
        assert pdf_bytes.startswith(b"%PDF-")
        
        resp = client.get(f"/api/analysis/{analysis_id}/report/pdf")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/pdf"
    finally:
        db_session.query(Analysis).filter(Analysis.id == analysis_id).delete()
        db_session.commit()

def test_real_gap_scores_and_signal_values_preserved(db_session):
    """
    Verifies that real stored gap scores (R, I, T, L, S) are preserved accurately
    without fabrication or loss of numerical precision.
    """
    analysis_id = "test_precise_scores_analysis"
    analysis = Analysis(id=analysis_id, status="COMPLETED", seed_text="Testing numerical fidelity")
    cand = GapCandidateDB(
        id="test_precise_cand",
        analysis_id=analysis_id,
        candidate_id="cand_precise_1",
        topic_indices=[0, 2],
        final_gap_score=0.742,
        rarity_score=0.811,
        intersection_score=0.925,
        temporal_score=0.450,
        limitation_score=0.620,
        semantic_support_score=0.330,
        confidence_level="High",
        reasoning_signals=["Sparse intersection", "Declining temporal velocity"]
    )
    db_session.add_all([analysis, cand])
    db_session.commit()
    
    try:
        json_rep = generate_json_report(db_session, analysis_id)
        assert len(json_rep["candidate_gap_signals"]) == 1
        c = json_rep["candidate_gap_signals"][0]
        assert c["final_score"] == 0.742
        assert c["rarity_score"] == 0.811
        assert c["intersection_score"] == 0.925
        assert c["temporal_score"] == 0.450
        assert c["limitation_score"] == 0.620
        assert c["semantic_score"] == 0.330
        assert c["confidence_level"] == "High"
        
        pdf_bytes = generate_pdf_report(db_session, analysis_id)
        assert pdf_bytes.startswith(b"%PDF-")
    finally:
        db_session.query(GapCandidateDB).filter(GapCandidateDB.analysis_id == analysis_id).delete()
        db_session.query(Analysis).filter(Analysis.id == analysis_id).delete()
        db_session.commit()

def test_dynamic_filename_formatting_and_sanitization():
    """
    Verifies filename generation:
    - Target: <Paper_Title>_Report_HH-MM.pdf
    - Cleans control chars, line numbers, and non-alphanumeric chars
    - Normalizes spaces to underscores
    - Avoids excessive length
    """
    # 1. Standard paper title with leading numbering and non-printable control characters
    raw_title = "1\nAn Automated Capability\x15Expression Gap Analysis\nFramework for Professional Readiness Assessment and Evaluation"
    fixed_time = datetime(2026, 10, 27, 18, 42)
    fn = build_report_filename(raw_title, timestamp=fixed_time)
    assert fn == "Automated_Capability_Expression_Gap_Analysis_Report_18-42.pdf"
    
    # 2. Punctuation, colon, and slash handling
    punct_title = "Deep Learning: Advances & Limitations (A Survey / 2026)"
    fn2 = build_report_filename(punct_title, timestamp=fixed_time)
    assert fn2 == "Deep_Learning_Advances_Limitations_A_Survey_2026_Report_18-42.pdf"
    
    # 3. None / Empty title fallback
    fn3 = build_report_filename(None, timestamp=fixed_time)
    assert fn3 == "Untitled_Research_Analysis_Report_18-42.pdf"
    
    # 4. Long title truncation on word boundaries (must not exceed ~70 chars total)
    very_long = "Investigating the Theoretical Foundations and Empirical Dynamics of Large Multi-Modal Generative Models Across Distributed Architectures and Edge Heterogeneity"
    fn4 = build_report_filename(very_long, timestamp=fixed_time)
    assert len(fn4) <= 80
    assert fn4.endswith("_Report_18-42.pdf")
    assert not fn4.endswith("__Report_18-42.pdf")

def test_pdf_attachment_headers_and_content_type(db_session):
    """
    Verifies that the PDF export endpoint sets:
    - Content-Type: application/pdf
    - Content-Disposition: attachment; filename="..."; filename*=UTF-8''...
    """
    analysis_id = "test_headers_analysis"
    analysis = Analysis(
        id=analysis_id,
        status="COMPLETED",
        seed_text="An Automated Capability-Expression Gap Analysis Framework"
    )
    db_session.add(analysis)
    db_session.commit()
    
    try:
        resp = client.get(f"/api/analysis/{analysis_id}/report/pdf")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/pdf"
        
        disp = resp.headers["content-disposition"]
        assert "attachment" in disp
        assert "filename=" in disp
        assert "filename*=" in disp
        assert ".pdf" in disp
        assert "Report_" in disp
    finally:
        db_session.query(Analysis).filter(Analysis.id == analysis_id).delete()
        db_session.commit()

def test_deterministic_fallback_when_llm_fails(db_session):
    """
    Verifies that when NemotronClient fails or times out, report generation
    gracefully falls back to deterministic synthesis and does not fail.
    """
    analysis_id = "test_llm_fallback_analysis"
    analysis = Analysis(
        id=analysis_id,
        status="COMPLETED",
        seed_text="Quantum Computing for Optimization in Logistics"
    )
    db_session.add(analysis)
    db_session.commit()
    
    try:
        with patch("app.services.report_generator.NemotronClient") as mock_client_cls:
            mock_instance = MagicMock()
            mock_instance.is_configured.return_value = True
            mock_instance.post_chat_completion.side_effect = TimeoutError("Simulated LLM Timeout")
            mock_client_cls.return_value = mock_instance
            
            # Generating report should not crash, but fallback gracefully
            rep = generate_json_report(db_session, analysis_id)
            assert rep["analysis_id"] == analysis_id
            assert "Quantum Computing" in rep["seed_paper"]["title"]
            assert rep["executive_summary_badge"].startswith("Algorithmic Analytical Synthesis")
            
            # PDF generation must succeed
            pdf_bytes = generate_pdf_report(db_session, analysis_id)
            assert pdf_bytes.startswith(b"%PDF-")
    finally:
        db_session.query(Analysis).filter(Analysis.id == analysis_id).delete()
        db_session.commit()

def test_preservation_of_existing_json_export_structure(db_session):
    """
    Ensures all keys previously expected by frontend and API consumers remain present.
    """
    analysis_id = "test_json_structure_analysis"
    analysis = Analysis(id=analysis_id, status="COMPLETED", seed_text="Preservation of API contracts")
    db_session.add(analysis)
    db_session.commit()
    
    try:
        resp = client.get(f"/api/analysis/{analysis_id}/report/json")
        assert resp.status_code == 200
        data = resp.json()
        
        # Original required keys
        assert "report_title" in data
        assert "generated_at" in data
        assert "analysis_id" in data
        assert "corpus_size" in data
        assert "topics" in data
        assert "latent_dimensions" in data
        assert "temporal_analysis" in data
        assert "candidate_gap_signals" in data
        assert "limitations" in data
        
        # Enriched keys
        assert "seed_paper" in data
        assert "corpus_metadata" in data
        assert "references" in data
    finally:
        db_session.query(Analysis).filter(Analysis.id == analysis_id).delete()
        db_session.commit()

def test_sanitize_pdf_text_unicode_safety():
    """
    Verifies that mathematical and typographic unicode symbols do not cause encoding errors.
    """
    unsafe_text = "Analysis of ∈-subspaces where α ≤ β ≠ γ ± 1 and “quotes” are used with em—dash and \x15 control chars."
    clean = sanitize_pdf_text(unsafe_text)
    assert "\x15" not in clean
    assert "in-subspaces" in clean or "in" in clean
    assert "<=" in clean
    assert "!=" in clean
    assert "+/-" in clean
    assert '"quotes"' in clean
    assert "-" in clean

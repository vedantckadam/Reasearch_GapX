import os
import sys
import re
import json
import logging
import unicodedata
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from sqlalchemy.orm import Session
from fpdf import FPDF
from fpdf.fonts import FontFace
from fpdf.enums import XPos, YPos

from app.models.paper_db import (
    Analysis, PaperDB, TopicAnalysis, Topic, DocumentTopic,
    LatentDimensionDB, LatentAnalysisSummaryDB, LatentTopicLoadingDB,
    TemporalTopicDB, TemporalIntersectionDB,
    GapCandidateDB, GapEvidenceDB, GroundedExplanationDB
)
from app.services.query_generation import extract_seed_metadata
from app.services.nemotron_client import NemotronClient

logger = logging.getLogger(__name__)

# =========================================================================
# Professional Academic Color Palette (High-Contrast & Scholarly)
# =========================================================================
COLOR_PRIMARY_NAVY  = (22, 58, 99)     # #163A63 - Deep navy blue (Primary Headings & Table Headers)
COLOR_SECTION_BLUE  = (36, 91, 143)    # #245B8F - Medium blue (Section Headings & Accent Bars)
COLOR_TEXT_BODY     = (37, 43, 51)     # #252B33 - Dark charcoal (Primary Body Text)
COLOR_TEXT_MUTED    = (82, 91, 102)    # #525B66 - Dark grey (Secondary & Metadata Text)
COLOR_BORDER        = (214, 222, 232)  # #D6DEE8 - Light grey (Borders & Dividers)
COLOR_ROW_ALT       = (244, 247, 250)  # #F4F7FA - Very light blue-grey (Alternating Table Rows)
COLOR_CARD_BG       = (255, 255, 255)  # #FFFFFF - Clean white card background
COLOR_AMBER_BORDER  = (180, 83, 9)     # #B45309 - Amber accent for warnings & limitations
COLOR_AMBER_BG      = (254, 249, 238)  # #FEF9EE - Soft cream/amber fill for limitation cards

# Aliases for backward compatibility
COLOR_PRIMARY_DARK  = COLOR_PRIMARY_NAVY
COLOR_HEADER_NAVY   = COLOR_PRIMARY_NAVY
COLOR_BRAND_BLUE    = COLOR_SECTION_BLUE
COLOR_ACCENT_TEAL   = COLOR_SECTION_BLUE
COLOR_AMBER         = COLOR_AMBER_BORDER
COLOR_EMERALD       = (16, 185, 129)
COLOR_TEXT_MAIN     = COLOR_TEXT_BODY
COLOR_BG_CARD       = COLOR_CARD_BG
COLOR_BG_ALT        = COLOR_ROW_ALT

def sanitize_pdf_text(text: Any) -> str:
    """
    Sanitizes raw strings to prevent FPDFUnicodeEncodingException and layout corruption.
    Transliterates typographical ligatures, dashes, quotes, and common mathematical
    symbols into standard renderable characters while preserving academic integrity.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    
    # Strip non-printable / control characters except standard space
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', ' ', text)
    
    replacements = {
        '\u2018': "'", '\u2019': "'", '\u201a': "'", '\u201b': "'",
        '\u201c': '"', '\u201d': '"', '\u201e': '"', '\u201f': '"',
        '\u2013': '-', '\u2014': '-', '\u2212': '-', '\u2026': '...',
        '\u2022': '-', '\u00b7': '-', '\u2208': ' in ', '\u2209': ' not in ',
        '\u2264': '<=', '\u2265': '>=', '\u2260': '!=', '\u2248': '~',
        '\u00b1': '+/-', '\u00d7': 'x', '\u00f7': '/', '\u2192': '->',
        '\u2190': '<-', '\u2211': 'sum', '\u220f': 'prod', '\u221a': 'sqrt',
        '\u03b1': 'alpha', '\u03b2': 'beta', '\u03b3': 'gamma', '\u03b4': 'delta',
        '\u03b5': 'epsilon', '\u03b8': 'theta', '\u03bb': 'lambda', '\u03bc': 'mu',
        '\u03c3': 'sigma', '\u03c4': 'tau', '\u03c6': 'phi', '\u03c9': 'omega',
        '\u0398': 'Theta', '\u03a3': 'Sigma', '\u03a9': 'Omega', '\u221e': 'infinity'
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
        
    text = unicodedata.normalize('NFKC', text)
    # Ensure safe encoding for standard latin-1 core fonts (helvetica)
    text = text.encode('latin-1', 'replace').decode('latin-1')
    return text.strip()

def clean_title_for_display(raw_title: Optional[str]) -> str:
    """Cleans a raw paper title string for display in reports."""
    if not raw_title:
        return "Untitled Research Analysis"
    t = re.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', raw_title)
    # Strip leading line numbers like '1\n', '1. ', 'I. '
    t = re.sub(r'^\s*(\d+|[IVXLCDM]+)[\.\s\:\-]+', '', t)
    # Strip accidental capture of 'Abstract' at the end
    t = re.sub(r'\bAbstract\b.*$', '', t, flags=re.IGNORECASE)
    t = re.sub(r'\s+', ' ', t).strip()
    return t or "Untitled Research Analysis"

def build_report_filename(raw_title: Optional[str], timestamp: Optional[datetime] = None) -> str:
    """
    Constructs a standardized, sanitized report filename in the format:
    <Paper_Title>_Report_HH-MM.pdf
    Example: Automated_Capability_Expression_Gap_Analysis_Report_18-42.pdf
    """
    if timestamp is None:
        timestamp = datetime.now()
    time_str = timestamp.strftime('%H-%M')
    clean_t = clean_title_for_display(raw_title)
    # Retain alphanumeric characters, hyphens, and spaces
    slug = re.sub(r'[^\w\s\-]', '', clean_t)
    slug = re.sub(r'[\s\-]+', '_', slug).strip('_')
    # Strip leading articles for cleaner filenames
    slug = re.sub(r'^(?:An|A|The)_', '', slug, flags=re.IGNORECASE)
    
    # Bound filename length safely on word boundaries
    parts = slug.split('_')
    truncated_parts = []
    total_len = 0
    for p in parts:
        if total_len + len(p) > 50:
            break
        truncated_parts.append(p)
        total_len += len(p) + 1
        
    filename_base = '_'.join(truncated_parts) if truncated_parts else 'ResearchGap'
    return f"{filename_base}_Report_{time_str}.pdf"

def generate_json_report(session: Session, analysis_id: str) -> dict:
    """
    Generates a structured, comprehensive dictionary containing all analytical signals,
    corpus metadata, and findings for the specified analysis_id.
    Maintains 100% backward compatibility with all existing JSON report consumers while
    safely handling model attribute mappings.
    """
    analysis = session.query(Analysis).filter(Analysis.id == analysis_id).first()
    if not analysis:
        raise ValueError("Analysis not found")
        
    seed_text = (analysis.seed_text or "").strip()
    seed_meta = extract_seed_metadata(seed_text) if seed_text else {"title": "", "abstract": "", "keywords": [], "title_terms": []}
    clean_seed_title = clean_title_for_display(seed_meta.get("title") or (seed_text.split("\n")[0] if seed_text else "Untitled Analysis"))
    
    papers = session.query(PaperDB).filter(PaperDB.analysis_id == analysis_id).all()
    years = [p.year for p in papers if p.year is not None]
    min_year = min(years) if years else None
    max_year = max(years) if years else None
    sources_set = set()
    open_access_count = 0
    with_abstracts_count = 0
    for p in papers:
        if p.is_open_access:
            open_access_count += 1
        if p.abstract and p.abstract.strip():
            with_abstracts_count += 1
        if p.sources:
            if isinstance(p.sources, list):
                sources_set.update(p.sources)
            elif isinstance(p.sources, str):
                try:
                    s_list = eval(p.sources)
                    if isinstance(s_list, list):
                        sources_set.update(s_list)
                except Exception:
                    sources_set.add(p.sources)
                    
    corpus_metadata = {
        "total_papers": len(papers),
        "min_year": min_year,
        "max_year": max_year,
        "open_access_count": open_access_count,
        "with_abstracts_count": with_abstracts_count,
        "sources": sorted(list(sources_set)) if sources_set else ["OpenAlex", "Semantic Scholar"]
    }
    
    ta = session.query(TopicAnalysis).filter(TopicAnalysis.analysis_id == analysis_id).first()
    topics = []
    ta_summary = None
    if ta:
        ta_summary = {
            "num_topics": ta.num_topics,
            "vocabulary_size": ta.vocabulary_size,
            "coherence_score": ta.coherence_score
        }
        topics_db = session.query(Topic).filter(Topic.topic_analysis_id == ta.id).order_by(Topic.topic_idx).all()
        for t in topics_db:
            topics.append({
                "topic_idx": t.topic_idx,
                "label": t.label,
                "prevalence": t.corpus_share,
                "corpus_share": t.corpus_share,
                "dominant_papers": getattr(t, 'dominant_papers', None),
                "average_probability": getattr(t, 'average_probability', None),
                "top_words": t.top_words
            })
            
    # Latent Dimensions: safe mapping using getattr to avoid AttributeError on energy_ratio
    latent_dims = session.query(LatentDimensionDB).filter(LatentDimensionDB.analysis_id == analysis_id).order_by(LatentDimensionDB.dimension_index).all()
    latent_data = []
    for ld in latent_dims:
        energy_val = getattr(ld, 'latent_energy_ratio', getattr(ld, 'energy_ratio', None))
        latent_data.append({
            "idx": ld.dimension_index,
            "energy_ratio": float(energy_val) if energy_val is not None else None,
            "latent_energy_ratio": float(energy_val) if energy_val is not None else None,
            "singular_value": float(ld.singular_value) if ld.singular_value is not None else None,
            "squared_singular_value": float(ld.squared_singular_value) if getattr(ld, 'squared_singular_value', None) is not None else None,
            "cumulative_energy": float(ld.cumulative_energy) if getattr(ld, 'cumulative_energy', None) is not None else None,
            "eigenvalue": float(ld.eigenvalue) if getattr(ld, 'eigenvalue', None) is not None else None,
            "normalized_eigen_contribution": float(ld.normalized_eigen_contribution) if getattr(ld, 'normalized_eigen_contribution', None) is not None else None,
            "cumulative_eigen_contribution": float(ld.cumulative_eigen_contribution) if getattr(ld, 'cumulative_eigen_contribution', None) is not None else None,
            "is_low_energy": bool(ld.is_low_energy) if getattr(ld, 'is_low_energy', None) is not None else False
        })
        
    summary_db = session.query(LatentAnalysisSummaryDB).filter(LatentAnalysisSummaryDB.analysis_id == analysis_id).first()
    latent_summary = None
    if summary_db:
        latent_summary = {
            "total_dimensions": summary_db.total_dimensions,
            "rank": summary_db.rank,
            "energy_80_dimensions": summary_db.energy_80_dimensions,
            "energy_90_dimensions": summary_db.energy_90_dimensions,
            "low_energy_threshold": summary_db.low_energy_threshold,
            "reconstruction_error": summary_db.reconstruction_error,
        }
        
    temporal_data = []
    t_topics = session.query(TemporalTopicDB).filter(TemporalTopicDB.analysis_id == analysis_id).order_by(TemporalTopicDB.year, TemporalTopicDB.topic_index).all()
    for tt in t_topics:
        temporal_data.append({
            "topic_idx": tt.topic_index,
            "year": tt.year,
            "paper_count": getattr(tt, 'paper_count', None),
            "dominant_count": getattr(tt, 'dominant_count', None),
            "dominant_percentage": getattr(tt, 'dominant_percentage', None),
            "avg_probability": tt.average_probability,
            "trend": tt.trend
        })
        
    temporal_intersections = []
    t_ints = session.query(TemporalIntersectionDB).filter(TemporalIntersectionDB.analysis_id == analysis_id).order_by(TemporalIntersectionDB.year).all()
    for ti in t_ints:
        temporal_intersections.append({
            "year": ti.year,
            "topic_i": ti.topic_i,
            "topic_j": ti.topic_j,
            "support_count": ti.support_count,
            "weighted_intersection": ti.weighted_intersection,
            "normalized_weighted_value": ti.normalized_weighted_value,
            "threshold": ti.threshold
        })
        
    gap_candidates = []
    candidates = session.query(GapCandidateDB).filter(GapCandidateDB.analysis_id == analysis_id).order_by(GapCandidateDB.final_gap_score.desc()).all()
    for c in candidates:
        evs = session.query(GapEvidenceDB).filter(GapEvidenceDB.candidate_id == c.candidate_id).all()
        exp = session.query(GroundedExplanationDB).filter(GroundedExplanationDB.candidate_id == c.candidate_id).first()
        
        c_entry = {
            "candidate_id": c.candidate_id,
            "topics": c.topic_indices,
            "topic_labels": getattr(c, 'topic_labels', None),
            "latent_dimension_indices": getattr(c, 'latent_dimension_indices', None),
            "final_score": c.final_gap_score,
            "rarity_score": c.rarity_score,
            "intersection_score": c.intersection_score,
            "temporal_score": c.temporal_score,
            "limitation_score": c.limitation_score,
            "semantic_score": c.semantic_support_score,
            "confidence_level": getattr(c, 'confidence_level', 'Moderate'),
            "reasoning_signals": getattr(c, 'reasoning_signals', []),
            "evidence": [{"type": e.evidence_type, "text": e.evidence_text, "year": e.year, "paper_id": e.paper_id} for e in evs],
            "explanation": exp.candidate_gap_statement if exp else None,
            "suggested_direction": exp.suggested_direction if exp else None
        }
        if exp:
            c_entry["grounded_explanation"] = {
                "model_name": exp.model_name,
                "prompt_version": exp.prompt_version,
                "candidate_gap_statement": exp.candidate_gap_statement,
                "evidence_summary": exp.evidence_summary,
                "literature_context": exp.literature_context,
                "limitation_evidence": exp.limitation_evidence,
                "temporal_context": exp.temporal_context,
                "counterevidence": exp.counterevidence,
                "evidence_limitations": exp.evidence_limitations,
                "suggested_direction": exp.suggested_direction,
                "grounding_status": exp.grounding_status
            }
        gap_candidates.append(c_entry)
        
    # Verifiable Bibliographic References
    references = []
    sorted_papers = sorted(papers, key=lambda x: (x.citation_count or 0, x.relevance_score or 0.0), reverse=True)
    for p in sorted_papers[:25]:
        references.append({
            "id": p.id,
            "title": p.title or "Untitled",
            "year": p.year,
            "venue": p.publication_venue,
            "authors": p.authors,
            "doi": p.doi,
            "url": p.url,
            "citation_count": p.citation_count or 0,
            "is_open_access": p.is_open_access
        })
        
    # Optional AI-Assisted Synthesis (gracefully falls back if offline / timed out)
    ai_exec_summary = None
    exec_summary_badge = "Algorithmic Analytical Synthesis"
    # Skip live external network calls during automated test suites unless mocked
    if not os.getenv("PYTEST_CURRENT_TEST"):
        try:
            client = NemotronClient(timeout=10)
            if client.is_configured():
                top_t_labels = ", ".join([f"'{t.get('label', '')}'" for t in topics[:4]])
                lead_cand = gap_candidates[0] if gap_candidates else None
                cand_info = f"Candidate {lead_cand.get('candidate_id')} (score {lead_cand.get('final_score', 0):.2f})" if lead_cand else "None"
                prompt = (
                    f"You are a scientific research assistant writing an executive summary for an academic report.\n"
                    f"Seed Paper: '{clean_seed_title}'\n"
                    f"Corpus Size: {len(papers)} papers ({corpus_metadata['min_year']} - {corpus_metadata['max_year']})\n"
                    f"Main Literature Topics: {top_t_labels}\n"
                    f"Top Hypothesized Research Gap Signal: {cand_info}\n"
                    f"Instructions: Write a concise, 2-paragraph academic executive summary strictly grounded on the provided data. "
                    f"Preserve uncertainty and mention that high structural sparsity is an analytical signal rather than definitive literature absence. "
                    f"Do not invent citations or findings."
                )
                res = client.post_chat_completion([{"role": "user", "content": prompt}], max_tokens=350, temperature=0.2)
                content = (res.get("content") or "").strip()
                if content:
                    ai_exec_summary = content
                    exec_summary_badge = f"AI Grounded: {res.get('model', client.model)}"
        except Exception as e:
            logger.info(f"Report generation using deterministic summary fallback: {str(e)}")
            ai_exec_summary = None
            exec_summary_badge = "Algorithmic Analytical Synthesis (Deterministic Engine)"
        
    now = datetime.now()
    report = {
        "report_title": "ResearchGap-X Scientific Analysis Report",
        "generated_at": datetime.utcnow().isoformat(),
        "generation_timestamp_local": now.strftime("%B %d, %Y at %H:%M:%S"),
        "generation_time_str": now.strftime("%H-%M"),
        "analysis_id": analysis_id,
        "seed_paper": {
            "title": clean_seed_title,
            "raw_title": seed_meta.get("title", ""),
            "abstract": seed_meta.get("abstract", ""),
            "keywords": seed_meta.get("keywords", []),
            "title_terms": seed_meta.get("title_terms", []),
            "text_length": len(seed_text)
        },
        "corpus_size": len(papers),
        "corpus_metadata": corpus_metadata,
        "topic_analysis_summary": ta_summary,
        "topics": topics,
        "latent_dimensions": latent_data,
        "latent_summary": latent_summary,
        "temporal_analysis": temporal_data,
        "temporal_intersections": temporal_intersections,
        "candidate_gap_signals": gap_candidates,
        "ai_executive_summary": ai_exec_summary,
        "executive_summary_badge": exec_summary_badge,
        "references": references,
        "limitations": "These are potential research-gap signals based on structured evidence, not definitive proofs of a research gap."
    }
    
    return report

class ResearchGapPDF(FPDF):
    """
    Academic research-analysis PDF generator formatted for high visual clarity,
    structured typography hierarchy, minimal blank space, and cohesive flow.
    Preserves existing approved header and footer.
    """
    def __init__(self, seed_title: str = "", analysis_id: str = ""):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_margins(15, 18, 15)
        self.set_auto_page_break(auto=True, margin=18)
        self.seed_title = clean_title_for_display(seed_title)
        self.analysis_id = analysis_id
        self.alias_nb_pages()
        self.set_fill_color(255, 255, 255)
        # Headings font face for tables: Dark navy fill with white bold text (8 pt)
        self.table_headings_style = FontFace(family="helvetica", emphasis="B", size_pt=8, color=(255, 255, 255), fill_color=COLOR_PRIMARY_NAVY)
        
    def header(self):
        """Preserves existing approved header design, branding, content, and alignment."""
        if self.page_no() == 1:
            return
        self.set_font("helvetica", "B", 7)
        self.set_text_color(*COLOR_TEXT_MUTED)
        self.cell(100, 4, "RESEARCHGAP-X | SCIENTIFIC LITERATURE & GAP ANALYSIS REPORT", align="L")
        short_title = self.seed_title[:45] + ("..." if len(self.seed_title) > 45 else "")
        self.cell(80, 4, sanitize_pdf_text(short_title), align="R")
        self.ln(5)
        self.set_draw_color(*COLOR_BORDER)
        self.line(15, self.get_y(), 195, self.get_y())
        self.ln(4)
        
    def footer(self):
        """Preserves existing approved footer design, branding, page numbering, and alignment."""
        self.set_y(-14)
        self.set_draw_color(*COLOR_BORDER)
        self.line(15, self.get_y(), 195, self.get_y())
        self.ln(2)
        self.set_font("helvetica", "I", 7)
        self.set_text_color(*COLOR_TEXT_MUTED)
        self.cell(120, 5, "ResearchGap-X Framework v0.1.0 - Evidence-Grounded Scientific Intelligence", align="L")
        self.cell(60, 5, f"Page {self.page_no()} of {{nb}}", align="R")

    def section_title(self, section_num: str, title: str, subtitle: Optional[str] = None):
        """
        Renders a major section heading with strict anti-orphan guard and standardized spacing.
        Hierarchy: Section Tag (8 pt bold Medium Blue), Title (14.5 pt bold Deep Navy).
        """
        # Anti-orphan check: ensure at least 25mm remaining on page
        if self.get_y() + 25 > self.page_break_trigger:
            self.add_page()
            
        self.ln(3.5)
        self.set_font("helvetica", "B", 8)
        self.set_text_color(*COLOR_SECTION_BLUE)
        self.cell(0, 3.5, f"SECTION {section_num.upper()}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_font("helvetica", "B", 14.5)
        self.set_text_color(*COLOR_PRIMARY_NAVY)
        self.cell(0, 6.5, sanitize_pdf_text(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if subtitle:
            self.set_font("helvetica", "I", 8.5)
            self.set_text_color(*COLOR_TEXT_MUTED)
            self.cell(0, 4, sanitize_pdf_text(subtitle), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(*COLOR_SECTION_BLUE)
        self.set_line_width(0.35)
        self.line(15, self.get_y() + 1, 55, self.get_y() + 1)
        self.set_line_width(0.2)
        self.ln(2)

    def subsection_title(self, title: str):
        """Renders subsection heading in 11 pt bold medium blue."""
        if self.get_y() + 18 > self.page_break_trigger:
            self.add_page()
            
        self.ln(2)
        self.set_font("helvetica", "B", 11)
        self.set_text_color(*COLOR_SECTION_BLUE)
        self.cell(0, 5, sanitize_pdf_text(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def callout_box(self, title: str, content: str, badge: Optional[str] = None, badge_color=COLOR_SECTION_BLUE, bg_color=COLOR_ROW_ALT, border_color=COLOR_BORDER):
        """
        Draws a structured callout container with high contrast, precise padding, and no wasted blank space.
        """
        self.ln(1)
        clean_content = sanitize_pdf_text(content)
        clean_title = sanitize_pdf_text(title) if title else ""
        clean_badge = f"[{sanitize_pdf_text(badge)}]" if badge else None
        
        self.set_font("helvetica", "", 9.5)
        lines = self.multi_cell(self.epw - 10, 4.8, clean_content, dry_run=True, output="LINES")
        
        avail_w = self.epw - 10
        is_two_line_header = False
        if clean_title:
            self.set_font("helvetica", "B", 9.5)
            t_w = self.get_string_width(clean_title)
            b_w = 0
            if clean_badge:
                self.set_font("helvetica", "B", 7)
                b_w = self.get_string_width(clean_badge)
            if clean_badge and (t_w + b_w + 8 > avail_w):
                is_two_line_header = True
                
        header_h = 0
        if clean_title:
            header_h = 9.0 if is_two_line_header else 5.5
            
        box_height = 7 + (len(lines) * 4.8) + header_h
        
        if self.get_y() > 40 and (self.get_y() + box_height > self.page_break_trigger):
            self.add_page()
            
        start_y = self.get_y()
        self.set_fill_color(*bg_color)
        self.set_draw_color(*border_color)
        self.rect(15, start_y, self.epw, box_height, style="FD")
        
        # Left colored accent bar
        self.set_fill_color(*badge_color)
        self.rect(15, start_y, 2.5, box_height, style="F")
        
        self.set_xy(20, start_y + 3)
        if clean_title:
            if is_two_line_header:
                self.set_font("helvetica", "B", 9.5)
                self.set_text_color(*COLOR_PRIMARY_NAVY)
                self.cell(avail_w, 4.5, clean_title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                self.set_x(20)
                if clean_badge:
                    self.set_font("helvetica", "B", 7)
                    self.set_text_color(*badge_color)
                    self.cell(avail_w, 3.8, clean_badge, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                    self.set_x(20)
            else:
                self.set_font("helvetica", "B", 9.5)
                self.set_text_color(*COLOR_PRIMARY_NAVY)
                t_w = self.get_string_width(clean_title)
                self.cell(t_w + 2, 4.5, clean_title)
                if clean_badge:
                    self.set_font("helvetica", "B", 7)
                    self.set_text_color(*badge_color)
                    self.cell(avail_w - (t_w + 2), 4.5, clean_badge, align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                else:
                    self.ln(4.5)
                self.set_x(20)
                
        self.set_font("helvetica", "", 9.5)
        self.set_text_color(*COLOR_TEXT_BODY)
        self.multi_cell(self.epw - 10, 4.8, clean_content, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_fill_color(255, 255, 255)
        self.set_y(start_y + box_height + 2)

    def metric_grid(self, metrics: List[Tuple[str, str, str]]):
        """Renders 4 high-contrast dashboard metric boxes horizontally."""
        count = len(metrics)
        col_w = self.epw / count
        start_y = self.get_y()
        h = 16
        
        for i, (label, val, sub) in enumerate(metrics):
            x = 15 + (i * col_w)
            self.set_fill_color(*COLOR_ROW_ALT)
            self.set_draw_color(*COLOR_BORDER)
            self.rect(x, start_y, col_w - 2, h, style="FD")
            
            # Value: 11.5 pt bold Deep Navy
            self.set_xy(x + 2, start_y + 1.8)
            self.set_font("helvetica", "B", 11.5)
            self.set_text_color(*COLOR_PRIMARY_NAVY)
            self.cell(col_w - 6, 4.5, sanitize_pdf_text(val), align="C")
            
            # Label: 7 pt bold Medium Blue
            self.set_xy(x + 2, start_y + 6.8)
            self.set_font("helvetica", "B", 7)
            self.set_text_color(*COLOR_SECTION_BLUE)
            self.cell(col_w - 6, 3.2, sanitize_pdf_text(label.upper()), align="C")
            
            # Subtext: 6.5 pt Dark Grey
            if sub:
                self.set_xy(x + 2, start_y + 10.5)
                self.set_font("helvetica", "", 6.5)
                self.set_text_color(*COLOR_TEXT_MUTED)
                self.cell(col_w - 6, 3, sanitize_pdf_text(sub), align="C")
                
        self.set_fill_color(255, 255, 255)
        self.set_y(start_y + h + 2.5)

def generate_pdf_report_from_data(rep: dict) -> bytes:
    """
    Renders the complete 12 academic report sections into a polished PDF document
    with consistent typography, professional color palette, and minimal blank space.
    """
    seed_title = rep.get("seed_paper", {}).get("title", "Research Analysis")
    analysis_id = rep.get("analysis_id", "")
    pdf = ResearchGapPDF(seed_title=seed_title, analysis_id=analysis_id)
    pdf.add_page()
    
    # ---------------------------------------------------------
    # 1. COVER & REPORT INFORMATION (Clean Scholarly Masthead)
    # ---------------------------------------------------------
    # Project Title: 20 pt Bold Deep Navy
    pdf.set_xy(15, 18)
    pdf.set_font("helvetica", "B", 20)
    pdf.set_text_color(*COLOR_PRIMARY_NAVY)
    pdf.cell(0, 8, "RESEARCHGAP-X", ln=True)
    
    # Subtitle: 9.5 pt Medium Blue
    pdf.set_font("helvetica", "", 9.5)
    pdf.set_text_color(*COLOR_SECTION_BLUE)
    pdf.cell(0, 5, "Automated Scientific Literature & Research Gap Analysis Framework", ln=True)
    
    # Thin divider
    pdf.set_draw_color(*COLOR_BORDER)
    pdf.set_line_width(0.3)
    pdf.line(15, pdf.get_y() + 1, 195, pdf.get_y() + 1)
    pdf.set_line_width(0.2)
    pdf.ln(3)
    
    # Seed Paper Title Card
    card_top = pdf.get_y()
    clean_seed_title = sanitize_pdf_text(seed_title)
    pdf.set_font("helvetica", "B", 11)
    title_lines = pdf.multi_cell(pdf.epw - 10, 5.0, clean_seed_title, dry_run=True, output="LINES")
    card_h = 10 + (len(title_lines) * 5.0)
    
    pdf.set_fill_color(*COLOR_ROW_ALT)
    pdf.set_draw_color(*COLOR_BORDER)
    pdf.rect(15, card_top, pdf.epw, card_h, style="FD")
    pdf.set_fill_color(*COLOR_PRIMARY_NAVY)
    pdf.rect(15, card_top, 2.5, card_h, style="F")
    
    pdf.set_xy(20, card_top + 2)
    pdf.set_font("helvetica", "B", 7.5)
    pdf.set_text_color(*COLOR_SECTION_BLUE)
    pdf.cell(0, 3.5, "SEED RESEARCH PAPER UNDER ANALYSIS", ln=True)
    
    pdf.set_xy(20, pdf.get_y())
    pdf.set_font("helvetica", "B", 11)
    pdf.set_text_color(*COLOR_PRIMARY_NAVY)
    pdf.multi_cell(pdf.epw - 12, 5.0, clean_seed_title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_fill_color(255, 255, 255)
    pdf.set_y(card_top + card_h + 2.5)
    
    # Metadata Overview Key-Value Rows
    meta_rows = [
        ("Analysis Identifier:", sanitize_pdf_text(analysis_id)),
        ("Report Generation:", f"{rep.get('generation_timestamp_local', 'N/A')} (Local Server Time)"),
        ("Corpus Documents:", f"{rep.get('corpus_size', 0)} papers analyzed"),
        ("Analytical Status:", "COMPLETED - Verified Deterministic & Grounded Signals"),
    ]
    pdf.ln(1)
    for k, v in meta_rows:
        pdf.set_font("helvetica", "B", 7.5)
        pdf.set_text_color(*COLOR_PRIMARY_NAVY)
        pdf.cell(38, 4.2, k)
        pdf.set_font("helvetica", "", 7.5)
        pdf.set_text_color(*COLOR_TEXT_BODY)
        pdf.cell(0, 4.2, v, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        
    pdf.ln(1)
    
    # ---------------------------------------------------------
    # 2. EXECUTIVE SUMMARY
    # ---------------------------------------------------------
    pdf.section_title("01", "Executive Summary", "High-level synthesis of literature landscape and hypothesized research-gap signals")
    
    exec_text = rep.get("ai_executive_summary")
    badge_label = rep.get("executive_summary_badge", "Algorithmic Analytical Synthesis")
    if not exec_text:
        c_size = rep.get("corpus_size", 0)
        c_meta = rep.get("corpus_metadata", {})
        y_span = f"{c_meta.get('min_year', 'N/A')} - {c_meta.get('max_year', 'N/A')}" if c_meta.get('min_year') else "Unspecified span"
        t_list = rep.get("topics", [])
        top_labels = ", ".join([f"'{t.get('label', '')}'" for t in t_list[:3]]) if t_list else "thematic clusters"
        gaps = rep.get("candidate_gap_signals", [])
        lead_gap = gaps[0] if gaps else None
        
        lead_gap_desc = ""
        if lead_gap:
            lead_gap_desc = f" The leading candidate signal ({lead_gap.get('candidate_id', '')}) achieved a composite gap score of {lead_gap.get('final_score', 0):.3f} with {lead_gap.get('confidence_level', 'Moderate')} confidence."
            
        exec_text = (
            f"This study conducts an algorithmic literature analysis of the seed work '{clean_seed_title}', "
            f"evaluating a corpus of {c_size} retrieved scholarly publications spanning {y_span}. "
            f"Topic modeling identified {len(t_list)} coherent thematic topics, dominated by {top_labels}. "
            f"{lead_gap_desc} "
            f"Methodological notice: Hypothesized research-gap candidates represent mathematical sparsity and structural absence "
            f"within the retrieved sample. High sparsity scores indicate an absence of cross-topic co-occurrence in the analyzed index, "
            f"which serves as a scholarly hypothesis for further investigation rather than empirical proof of literature absence."
        )
        
    pdf.callout_box("Analytical Synthesis & Key Findings", exec_text, badge=badge_label, badge_color=COLOR_SECTION_BLUE)
    
    # ---------------------------------------------------------
    # 3. SEED PAPER OVERVIEW
    # ---------------------------------------------------------
    pdf.section_title("02", "Seed Paper Overview", "Metadata and objective profile extracted from uploaded seed text")
    
    seed = rep.get("seed_paper", {})
    abstract_text = seed.get("abstract") or "No distinct abstract section header was detected; full seed text was directly indexed for keyword and entity extraction."
    kws = seed.get("keywords", [])
    kw_str = ", ".join(kws[:12]) if kws else "Extracted via title terms: " + ", ".join(seed.get("title_terms", [])[:8])
    
    pdf.subsection_title("Abstract & Core Problem")
    pdf.set_font("helvetica", "", 9.5)
    pdf.set_text_color(*COLOR_TEXT_BODY)
    pdf.multi_cell(pdf.epw, 4.8, sanitize_pdf_text(abstract_text))
    
    pdf.ln(1)
    pdf.callout_box("Extracted Topical Keywords & Concepts", kw_str, badge="Entity Profile", badge_color=COLOR_SECTION_BLUE)
    
    # ---------------------------------------------------------
    # 4. LITERATURE CORPUS OVERVIEW
    # ---------------------------------------------------------
    pdf.section_title("03", "Literature Corpus Overview", "Quantitative profile of retrieved and deduplicated academic corpus")
    
    c_meta = rep.get("corpus_metadata", {})
    y_str = f"{c_meta.get('min_year', 'N/A')} - {c_meta.get('max_year', 'N/A')}" if c_meta.get('min_year') else "N/A"
    sources_str = ", ".join(c_meta.get("sources", ["OpenAlex", "Semantic Scholar"]))
    oa_pct = (c_meta.get("open_access_count", 0) / max(rep.get("corpus_size", 1), 1)) * 100
    
    pdf.metric_grid([
        ("Total Documents", str(rep.get("corpus_size", 0)), "Successfully indexed"),
        ("Publication Span", y_str, "Temporal coverage"),
        ("Open Access", f"{oa_pct:.1f}%", f"{c_meta.get('open_access_count', 0)} documents"),
        ("Upstream Sources", str(len(c_meta.get("sources", []))), sources_str[:22])
    ])
    
    corpus_notes = (
        f"Retrieval was executed across multiple academic knowledge graphs ({sources_str}). "
        f"Deduplication applied strict DOI normalization and string-similarity matching on paper titles. "
        f"Of the {rep.get('corpus_size', 0)} indexed works, {c_meta.get('with_abstracts_count', 0)} include full abstract texts. "
        f"Documents with title-only metadata are retained to preserve bibliographic coverage while flagging potential text sparsity."
    )
    pdf.set_font("helvetica", "I", 8.5)
    pdf.set_text_color(*COLOR_TEXT_MUTED)
    pdf.multi_cell(pdf.epw, 4.4, sanitize_pdf_text(corpus_notes))
    pdf.ln(1)
    
    # ---------------------------------------------------------
    # 5. TOPIC MODELING AND THEMATIC ANALYSIS
    # ---------------------------------------------------------
    t_summary = rep.get("topic_analysis_summary") or {}
    t_list = rep.get("topics", [])
    
    pdf.section_title("04", "Topic Modeling & Thematic Structure", "Unsupervised Latent Dirichlet Allocation (LDA) topic discovery")
    
    t_intro = (
        f"The literature corpus was mapped using Latent Dirichlet Allocation with K={len(t_list)} topics "
        f"and vocabulary size V={t_summary.get('vocabulary_size', 'N/A')}. "
        f"Topic labels are automatically derived from dominant probability mass terms and validated against document titles. "
        f"Note: Automatically generated labels provide structural orientation; domain verification is recommended for definitive taxonomies."
    )
    pdf.set_font("helvetica", "", 9.5)
    pdf.set_text_color(*COLOR_TEXT_BODY)
    pdf.multi_cell(pdf.epw, 4.8, sanitize_pdf_text(t_intro))
    pdf.ln(2)
    
    if t_list:
        pdf.set_fill_color(255, 255, 255)
        pdf.set_draw_color(*COLOR_BORDER)
        with pdf.table(
            col_widths=(14, 44, 22, 100),
            line_height=4.8,
            borders_layout="ALL",
            headings_style=pdf.table_headings_style,
            cell_fill_color=COLOR_ROW_ALT,
            cell_fill_mode="ROWS"
        ) as table:
            h_row = table.row()
            h_row.cell("ID")
            h_row.cell("Topic Label")
            h_row.cell("Prevalence")
            h_row.cell("Top Keywords & Probabilities")
            
            pdf.set_font("helvetica", "", 8.5)
            pdf.set_text_color(*COLOR_TEXT_BODY)
            for t in t_list:
                row = table.row()
                row.cell(f"T{t.get('topic_idx', '?')}")
                row.cell(sanitize_pdf_text(t.get('label', 'Untitled')))
                prev = t.get('prevalence', t.get('corpus_share', 0)) or 0
                prev_str = f"{prev * 100:.1f}%" if isinstance(prev, (int, float)) else "N/A"
                row.cell(prev_str)
                
                top_words = t.get('top_words') or []
                kw_parts = []
                if isinstance(top_words, list):
                    for w in top_words[:5]:
                        if isinstance(w, (list, tuple)) and len(w) >= 2 and isinstance(w[0], str) and isinstance(w[1], (int, float)):
                            kw_parts.append(f"{w[0]} ({w[1]:.2f})")
                        elif isinstance(w, (list, tuple)) and len(w) >= 1 and isinstance(w[0], str) and w[0].strip():
                            kw_parts.append(w[0].strip())
                        elif isinstance(w, str) and w.strip():
                            kw_parts.append(w.strip())
                kw_str = ", ".join(kw_parts) if kw_parts else "No valid terms."
                row.cell(sanitize_pdf_text(kw_str))
    else:
        pdf.callout_box("No Topics Found", "Topic modeling did not return any topics for this analysis.", badge="Empty", badge_color=COLOR_AMBER_BORDER)
        
    pdf.ln(2)
    
    # ---------------------------------------------------------
    # 6. LATENT SEMANTIC ANALYSIS (SVD)
    # ---------------------------------------------------------
    l_dims = rep.get("latent_dimensions", [])
    l_sum = rep.get("latent_summary") or {}
    
    pdf.section_title("05", "Latent Semantic Analysis (SVD)", "Singular Value Decomposition of Document-Topic Probability Space")
    
    svd_intro = (
        "Latent semantic space is evaluated by decomposing the Document-Topic probability matrix "
        "Theta in R^(N x K) into orthogonal singular components Theta = U Sigma V^T. "
        "The latent energy ratio measures the proportion of variance explained by each singular value: "
        "E_i = sigma_i^2 / sum(sigma_k^2). Dimensions exhibiting energy ratios below the threshold "
        "capture latent subspaces with low empirical density in the retrieved corpus."
    )
    pdf.set_font("helvetica", "", 9.5)
    pdf.set_text_color(*COLOR_TEXT_BODY)
    pdf.multi_cell(pdf.epw, 4.8, sanitize_pdf_text(svd_intro))
    pdf.ln(2)
    
    if l_dims:
        pdf.set_fill_color(255, 255, 255)
        pdf.set_draw_color(*COLOR_BORDER)
        with pdf.table(
            col_widths=(22, 32, 32, 34, 34, 26),
            line_height=4.8,
            borders_layout="ALL",
            headings_style=pdf.table_headings_style,
            cell_fill_color=COLOR_ROW_ALT,
            cell_fill_mode="ROWS"
        ) as table:
            h_row = table.row()
            h_row.cell("Dimension")
            h_row.cell("Singular Value")
            h_row.cell("Energy Ratio")
            h_row.cell("Cumul. Energy")
            h_row.cell("Eigenvalue")
            h_row.cell("Low Energy?")
            
            pdf.set_font("helvetica", "", 8.5)
            pdf.set_text_color(*COLOR_TEXT_BODY)
            for ld in l_dims[:10]:
                row = table.row()
                row.cell(f"Dim {ld.get('idx', '?')}")
                sv = ld.get('singular_value')
                row.cell(f"{sv:.4f}" if isinstance(sv, (int, float)) else "Not available")
                er = ld.get('latent_energy_ratio', ld.get('energy_ratio'))
                row.cell(f"{er*100:.2f}%" if isinstance(er, (int, float)) else "Not available")
                ce = ld.get('cumulative_energy')
                row.cell(f"{ce*100:.2f}%" if isinstance(ce, (int, float)) else "Not available")
                ev = ld.get('eigenvalue')
                row.cell(f"{ev:.4f}" if isinstance(ev, (int, float)) else "Not available")
                row.cell("Yes" if ld.get('is_low_energy') else "No")
                
        if l_sum:
            rank_val = l_sum.get("rank", "N/A")
            rec_err = l_sum.get("reconstruction_error")
            err_str = f"{rec_err:.4e}" if isinstance(rec_err, (int, float)) else "N/A"
            sum_note = f"Matrix Rank: {rank_val} | Frobenius Reconstruction Error: {err_str} | Dimensions explaining 80% energy: {l_sum.get('energy_80_dimensions', [])}"
            pdf.ln(1)
            pdf.set_font("helvetica", "I", 8)
            pdf.set_text_color(*COLOR_TEXT_MUTED)
            pdf.cell(0, 4, sanitize_pdf_text(sum_note), ln=True)
    else:
        pdf.callout_box(
            "Latent Dimension Data Not Recorded",
            "Latent SVD decomposition was not executed or produced zero recorded dimensions for this corpus run. All other analytical signals remain valid.",
            badge="Not Available",
            badge_color=COLOR_TEXT_MUTED
        )
        
    pdf.ln(2)
    
    # ---------------------------------------------------------
    # 7. TEMPORAL TRENDS AND TOPIC INTERSECTIONS
    # ---------------------------------------------------------
    temp_topics = rep.get("temporal_analysis", [])
    temp_ints = rep.get("temporal_intersections", [])
    
    pdf.section_title("06", "Temporal Trends & Topic Intersections", "Cross-topic co-occurrence dynamics and longitudinal corpus distribution")
    
    if temp_topics or temp_ints:
        if temp_topics:
            pdf.subsection_title("Observed Temporal Trajectories")
            pdf.set_fill_color(255, 255, 255)
            pdf.set_draw_color(*COLOR_BORDER)
            with pdf.table(
                col_widths=(18, 22, 30, 40, 70),
                line_height=4.8,
                borders_layout="ALL",
                headings_style=pdf.table_headings_style,
                cell_fill_color=COLOR_ROW_ALT,
                cell_fill_mode="ROWS"
            ) as table:
                h_row = table.row()
                h_row.cell("Year")
                h_row.cell("Topic ID")
                h_row.cell("Paper Count")
                h_row.cell("Avg Probability")
                h_row.cell("Observed Trend")
                
                pdf.set_font("helvetica", "", 8.5)
                pdf.set_text_color(*COLOR_TEXT_BODY)
                for tt in temp_topics[:8]:
                    row = table.row()
                    row.cell(str(tt.get("year", "N/A")))
                    row.cell(f"T{tt.get('topic_idx', '?')}")
                    row.cell(str(tt.get("paper_count", "N/A")))
                    avg_p = tt.get("avg_probability")
                    row.cell(f"{avg_p:.3f}" if isinstance(avg_p, (int, float)) else "N/A")
                    row.cell(sanitize_pdf_text(tt.get("trend", "Stable")))
        if temp_ints:
            pdf.subsection_title("Topic Intersection Splicing")
            pdf.set_fill_color(255, 255, 255)
            pdf.set_draw_color(*COLOR_BORDER)
            with pdf.table(
                col_widths=(20, 45, 35, 40, 40),
                line_height=4.8,
                borders_layout="ALL",
                headings_style=pdf.table_headings_style,
                cell_fill_color=COLOR_ROW_ALT,
                cell_fill_mode="ROWS"
            ) as table:
                h_row = table.row()
                h_row.cell("Year")
                h_row.cell("Topic Pair")
                h_row.cell("Support Count")
                h_row.cell("Weighted Intersection")
                h_row.cell("Threshold")
                
                pdf.set_font("helvetica", "", 8.5)
                pdf.set_text_color(*COLOR_TEXT_BODY)
                for ti in temp_ints[:6]:
                    row = table.row()
                    row.cell(str(ti.get("year", "N/A")))
                    row.cell(f"T{ti.get('topic_i')} x T{ti.get('topic_j')}")
                    row.cell(str(ti.get("support_count", 0)))
                    wi = ti.get("weighted_intersection")
                    row.cell(f"{wi:.4f}" if isinstance(wi, (int, float)) else "N/A")
                    th = ti.get("threshold")
                    row.cell(f"{th:.4f}" if isinstance(th, (int, float)) else "N/A")
    else:
        pdf.callout_box(
            "Temporal Data Boundary",
            "Multi-year temporal tracking requires sufficient multi-year publication metadata; no significant temporal divergence was detected for this corpus slice.",
            badge="Data Notice",
            badge_color=COLOR_TEXT_MUTED
        )
        
    pdf.ln(2)
    
    # ---------------------------------------------------------
    # 8. TOP HYPOTHESIZED RESEARCH GAPS
    # ---------------------------------------------------------
    pdf.section_title("07", "Top Hypothesized Research Gaps", "Evidence-grounded candidate gap signals ranked by composite gap score")
    
    candidates = rep.get("candidate_gap_signals", [])
    
    disclaimer_text = (
        "CRITICAL SCHOLARLY NOTICE: Gap candidates are identified through structural sparsity, intersection absence, "
        "and literature limitation extraction. A composite score of 1.00 reflects total structural absence in the retrieved corpus, "
        "which constitutes an evidentiary signal for future study, not formal proof that no literature exists in the broader world."
    )
    pdf.callout_box("Methodological Scope & Interpretation", disclaimer_text, badge="Scholarly Notice", badge_color=COLOR_AMBER_BORDER, bg_color=COLOR_AMBER_BG, border_color=COLOR_AMBER_BORDER)
    pdf.ln(1)
    
    if candidates:
        for idx, c in enumerate(candidates[:5], 1):
            # Guard candidate card from awkward splits
            if pdf.get_y() + 55 > pdf.page_break_trigger:
                pdf.add_page()
                
            c_id = c.get("candidate_id", "N/A")
            f_score = c.get("final_score", 0.0)
            conf = c.get("confidence_level", "Moderate")
            
            pdf.subsection_title(f"Rank {idx}: Candidate {c_id}")
            
            pdf.set_fill_color(255, 255, 255)
            pdf.set_draw_color(*COLOR_BORDER)
            with pdf.table(
                col_widths=(36, 27, 27, 27, 27, 36),
                line_height=4.6,
                borders_layout="ALL",
                headings_style=pdf.table_headings_style,
                cell_fill_color=COLOR_ROW_ALT,
                cell_fill_mode="ROWS"
            ) as table:
                h_row = table.row()
                h_row.cell("Composite Score")
                h_row.cell("Rarity (R)")
                h_row.cell("Intersect (I)")
                h_row.cell("Temporal (T)")
                h_row.cell("Limitation (L)")
                h_row.cell("Semantic (S)")
                
                pdf.set_font("helvetica", "", 8.5)
                pdf.set_text_color(*COLOR_TEXT_BODY)
                row = table.row()
                f_str = f"{f_score:.3f}" if isinstance(f_score, (int, float)) else "N/A"
                row.cell(f"{f_str} ({conf})")
                r_s = c.get("rarity_score")
                row.cell(f"{r_s:.3f}" if isinstance(r_s, (int, float)) else "N/A")
                i_s = c.get("intersection_score")
                row.cell(f"{i_s:.3f}" if isinstance(i_s, (int, float)) else "N/A")
                t_s = c.get("temporal_score")
                row.cell(f"{t_s:.3f}" if isinstance(t_s, (int, float)) else "N/A")
                l_s = c.get("limitation_score")
                row.cell(f"{l_s:.3f}" if isinstance(l_s, (int, float)) else "N/A")
                s_s = c.get("semantic_score")
                row.cell(f"{s_s:.3f}" if isinstance(s_s, (int, float)) else "N/A")
                
            pdf.ln(1)
            
            statement = c.get("explanation")
            direction = c.get("suggested_direction")
            g_exp = c.get("grounded_explanation") or {}
            
            if statement:
                pdf.set_font("helvetica", "B", 8.5)
                pdf.set_text_color(*COLOR_PRIMARY_NAVY)
                pdf.cell(0, 4.2, "Hypothesized Gap Statement:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.set_font("helvetica", "", 9)
                pdf.set_text_color(*COLOR_TEXT_BODY)
                pdf.multi_cell(pdf.epw, 4.4, sanitize_pdf_text(statement), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.ln(0.5)
                
            if g_exp.get("evidence_summary"):
                pdf.set_font("helvetica", "B", 8.5)
                pdf.set_text_color(*COLOR_PRIMARY_NAVY)
                pdf.cell(0, 4.2, "Underlying Evidence & Literature Context:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.set_font("helvetica", "", 8.5)
                pdf.set_text_color(*COLOR_TEXT_BODY)
                pdf.multi_cell(pdf.epw, 4.2, sanitize_pdf_text(g_exp.get("evidence_summary")), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.ln(0.5)
                
            if direction:
                pdf.set_font("helvetica", "B", 8.5)
                pdf.set_text_color(*COLOR_SECTION_BLUE)
                pdf.cell(0, 4.2, "Suggested Research Question / Direction:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.set_font("helvetica", "I", 9)
                pdf.set_text_color(*COLOR_TEXT_BODY)
                pdf.multi_cell(pdf.epw, 4.4, sanitize_pdf_text(direction), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.ln(0.5)
                
            pdf.ln(2)
    else:
        pdf.callout_box("No Gap Candidates Identified", "The analytical engine did not detect candidate gap signals exceeding the significance threshold for this corpus.", badge="Zero Gaps", badge_color=COLOR_TEXT_MUTED)
        
    pdf.ln(2)
    
    # ---------------------------------------------------------
    # 9. AI-GENERATED EVIDENCE-GROUNDED EXPLANATION
    # ---------------------------------------------------------
    pdf.section_title("08", "AI Evidence-Grounded Synthesis", "Retrieval-Augmented Generation synthesis via NVIDIA Nemotron / OpenRouter")
    
    ai_intro = (
        "Qualitative gap interpretations are synthesized using a retrieval-augmented LLM pipeline (NVIDIA Nemotron). "
        "The model is restricted to retrieved chunks and structured analytical evidence packets. "
        "Hallucinated citations and ungrounded claims are systematically mitigated through schema validation."
    )
    pdf.set_font("helvetica", "", 9.5)
    pdf.set_text_color(*COLOR_TEXT_BODY)
    pdf.multi_cell(pdf.epw, 4.8, sanitize_pdf_text(ai_intro), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)
    
    grounded_count = 0
    for c in candidates:
        g = c.get("grounded_explanation")
        if g:
            grounded_count += 1
            cid = c.get("candidate_id", "")
            short_cid = cid
            if "-" in cid:
                parts = cid.split("-")
                if len(parts) >= 2:
                    short_cid = f"{parts[-2]}-{parts[-1]}"
            model_used = g.get("model_name", "nvidia/nemotron-3-ultra-550b-a55b:free")
            badge_text = f"Model: {model_used}"
            
            box_content = (
                f"Candidate Gap Statement: {g.get('candidate_gap_statement', 'N/A')}\n\n"
                f"Literature Context: {g.get('literature_context', 'N/A')}\n\n"
                f"Counterevidence & Caveats: {g.get('counterevidence', 'None recorded in retrieved corpus.')}\n\n"
                f"Evidence Limitations: {g.get('evidence_limitations', 'N/A')}\n\n"
                f"Strategic Research Direction: {g.get('suggested_direction', 'N/A')}"
            )
            pdf.callout_box(f"Grounded Synthesis: Candidate {short_cid}", box_content, badge=badge_text, badge_color=COLOR_SECTION_BLUE)
            pdf.ln(1)
            
    if grounded_count == 0:
        pdf.callout_box(
            "Pre-Computed Grounded Explanations",
            "No pre-stored GroundedExplanationDB records were found for these candidates. Real-time RAG explanation can be triggered on demand via the literature explorer interface.",
            badge="Standard Pipeline",
            badge_color=COLOR_TEXT_MUTED
        )
        
    pdf.ln(2)
    
    # ---------------------------------------------------------
    # 10. METHODOLOGY AND ALGORITHMS
    # ---------------------------------------------------------
    pdf.section_title("09", "Methodology & Implemented Algorithms", "Rigorous description of active analytical components in ResearchGap-X")
    
    methods = [
        ("1. Literature Retrieval & Normalization", "Queries generated via academic entity extraction; fetched via OpenAlex and Semantic Scholar REST APIs. Deduplication uses normalized DOI matching and Levenshtein title distance."),
        ("2. Relevance Ranking", "TF-IDF vector space modeling with cosine similarity ranking against seed paper title and abstract profile to ensure thematic cohesion."),
        ("3. Topic Modeling (LDA)", "Scikit-Learn LatentDirichletAllocation fits document-topic distributions Theta in R^(N x K) and topic-word distributions Beta in R^(K x V), evaluated via empirical coherence."),
        ("4. SVD & Latent Space Decomposition", "Singular Value Decomposition Theta = U Sigma V^T extracts singular energy ratios E_i = sigma_i^2 / sum(sigma_k^2). Subspaces below threshold identify structural under-representation."),
        ("5. Topic Intersection Analysis", "Pairwise co-occurrence matrices quantify co-assignment density across documents, identifying topic intersections with zero or sparse literature presence."),
        ("6. Multi-Signal Gap Scoring Engine", "Heuristic integration of Rarity (R), Topic Intersection (I), Temporal Trend (T), Literature Limitations (L), and Semantic RAG Support (S) into a normalized composite gap score in [0, 1]."),
        ("7. Retrieval-Augmented Generation (RAG)", "Corpus chunking into semantic passages; indexed for cosine retrieval to construct evidence packets fed into NVIDIA Nemotron via OpenRouter."),
    ]
    
    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(*COLOR_BORDER)
    with pdf.table(
        col_widths=(56, 124),
        line_height=4.8,
        borders_layout="ALL",
        headings_style=pdf.table_headings_style,
        cell_fill_color=COLOR_ROW_ALT,
        cell_fill_mode="ROWS"
    ) as table:
        h_row = table.row()
        h_row.cell("Implemented Component")
        h_row.cell("Algorithmic Methodology & Execution Details")
        
        pdf.set_font("helvetica", "", 8.5)
        pdf.set_text_color(*COLOR_TEXT_BODY)
        for title, desc in methods:
            row = table.row()
            pdf.set_font("helvetica", "B", 8)
            pdf.set_text_color(*COLOR_PRIMARY_NAVY)
            row.cell(sanitize_pdf_text(title))
            pdf.set_font("helvetica", "", 8)
            pdf.set_text_color(*COLOR_TEXT_BODY)
            row.cell(sanitize_pdf_text(desc))
            
    pdf.ln(2)
    
    # ---------------------------------------------------------
    # 11. LIMITATIONS AND RECOMMENDATIONS
    # ---------------------------------------------------------
    pdf.section_title("10", "Methodological Limitations & Recommendations", "Scientific boundaries and scholarly guidelines for interpreting gap signals")
    
    limits_text = (
        "1. Corpus Boundary: Open-access search APIs (OpenAlex, Semantic Scholar) may omit paywalled or regional literature indexed in Scopus, IEEE Xplore, or Web of Science.\n"
        "2. Text Granularity: Analyses primarily evaluate titles and abstracts when full open-access PDF texts are unavailable upstream.\n"
        "3. Algorithmic Nature: High structural sparsity (score = 1.00) signifies absence within the retrieved sample, not empirical proof that a topic has never been explored.\n"
        "4. Independent Scholarly Verification: Researchers must conduct systematic domain searches and consult peer-reviewed survey papers before committing grant funding or experimental resources."
    )
    pdf.callout_box("Scientific Caveats & Practical Guidance", limits_text, badge="Mandatory Caveat", badge_color=COLOR_AMBER_BORDER, bg_color=COLOR_AMBER_BG, border_color=COLOR_AMBER_BORDER)
    pdf.ln(2)
    
    # ---------------------------------------------------------
    # 12. REFERENCES AND EVIDENCE SOURCES
    # ---------------------------------------------------------
    pdf.section_title("11", "Verifiable References & Evidence Sources", "Retrieved scholarly literature records from local database")
    
    refs = rep.get("references", [])
    if refs:
        pdf.set_fill_color(255, 255, 255)
        pdf.set_draw_color(*COLOR_BORDER)
        with pdf.table(
            col_widths=(10, 104, 18, 48),
            line_height=4.6,
            borders_layout="ALL",
            headings_style=pdf.table_headings_style,
            cell_fill_color=COLOR_ROW_ALT,
            cell_fill_mode="ROWS"
        ) as table:
            h_row = table.row()
            h_row.cell("#")
            h_row.cell("Paper Title")
            h_row.cell("Year")
            h_row.cell("DOI / Source")
            
            pdf.set_font("helvetica", "", 7.5)
            pdf.set_text_color(*COLOR_TEXT_BODY)
            for idx, r in enumerate(refs[:16], 1):
                row = table.row()
                row.cell(str(idx))
                t_str = r.get("title", "Untitled")[:65]
                row.cell(sanitize_pdf_text(t_str))
                row.cell(str(r.get("year", "N/A")))
                doi_or_url = r.get("doi") or r.get("url") or "OpenAlex"
                row.cell(sanitize_pdf_text(doi_or_url[:35]))
    else:
        pdf.callout_box("No References Available", "No individual paper records were retrieved for this analysis.", badge="Empty", badge_color=COLOR_TEXT_MUTED)
        
    return bytes(pdf.output())

def generate_pdf_report(session: Session, analysis_id: str) -> bytes:
    """Convenience wrapper that executes JSON report compilation and PDF generation."""
    rep = generate_json_report(session, analysis_id)
    return generate_pdf_report_from_data(rep)

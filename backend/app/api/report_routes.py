import re
import urllib.parse
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response, JSONResponse
from sqlalchemy.orm import Session
from app.models.paper_db import SessionLocal
from app.services.report_generator import (
    generate_json_report,
    generate_pdf_report_from_data,
    build_report_filename
)

router = APIRouter()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@router.get("/{analysis_id}/report/json")
def get_json_report(analysis_id: str, db: Session = Depends(get_db)):
    try:
        report = generate_json_report(db, analysis_id)
        return JSONResponse(content=report)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{analysis_id}/report/pdf")
def get_pdf_report(analysis_id: str, db: Session = Depends(get_db)):
    try:
        report_data = generate_json_report(db, analysis_id)
        seed_title = (report_data.get("seed_paper") or {}).get("title") or report_data.get("report_title")
        
        filename = build_report_filename(seed_title)
        pdf_bytes = generate_pdf_report_from_data(report_data)
        
        # ASCII fallback for legacy HTTP clients and RFC 5987 percent-encoding for Unicode safety
        ascii_filename = re.sub(r'[^\w\.\-]', '_', filename)
        encoded_filename = urllib.parse.quote(filename, safe="")
        
        headers = {
            "Content-Type": "application/pdf",
            "Content-Disposition": f'attachment; filename="{ascii_filename}"; filename*=UTF-8\'\'{encoded_filename}'
        }
        return Response(content=pdf_bytes, media_type="application/pdf", headers=headers)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

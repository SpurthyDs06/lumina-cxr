import hmac, io, os, secrets, threading, time
import numpy as np
from fastapi import Cookie, Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as PdfImage, Paragraph, SimpleDocTemplate, Spacer
from xml.sax.saxutils import escape

from xray_engine import predict_disease

NOTE = ("Research and screening support only, not a diagnosis. "
        "A qualified radiologist must review every image.")
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
sessions, lock = {}, threading.Lock()

def session(sid: str = Cookie(None)):
    s = sessions.get(sid)
    if not s or s["until"] < time.time():
        raise HTTPException(401, "Please sign in.")
    return s

@app.get("/")
def page():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"))

@app.post("/api/login")
def login(request: Request, response: Response, username: str = Form(""), password: str = Form("")):
    u, p = os.getenv("LUMINA_USER"), os.getenv("LUMINA_PASS")
    if not u or not p:
        raise HTTPException(500, "Set LUMINA_USER and LUMINA_PASS on the server.")
    if not (hmac.compare_digest(username.encode(), u.encode()) & hmac.compare_digest(password.encode(), p.encode())):
        time.sleep(1)
        raise HTTPException(401, "Wrong username or password.")
    sid = secrets.token_urlsafe(32)
    sessions[sid] = {"user": u, "until": time.time() + 3600, "history": [], "last": None}
    response.set_cookie("sid", sid, httponly=True, samesite="strict", max_age=3600,
                        secure=request.headers.get("x-forwarded-proto") == "https")
    return {}

@app.post("/api/logout")
def logout(response: Response, sid: str = Cookie(None)):
    sessions.pop(sid, None)
    response.delete_cookie("sid")
    return {}

@app.get("/api/me")
def me(s=Depends(session)):
    return {"user": s["user"], "history": s["history"], "note": NOTE, "info": ""}

@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), s=Depends(session)):
    data = file.file.read(10_000_001)
    if len(data) > 10_000_000:
        raise HTTPException(413, "Choose an image under 10 MB.")
    try:
        img = Image.open(io.BytesIO(data))
        assert img.format in ("PNG", "JPEG")
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
    except Exception:
        raise HTTPException(400, "Choose a valid PNG or JPG image.")
    with lock:
        probs = predict_disease(img)
    when = time.strftime("%d %b %Y, %H:%M UTC", time.gmtime())
    s["last"] = {"probs": probs, "insights": "", "when": when, "image": img}
    top = max(probs, key=probs.get)
    s["history"] = [{"when": when, "top": top, "p": probs[top]}] + s["history"][:4]
    return {"probs": probs, "insights": "", "when": when}

@app.get("/api/report")
def report(s=Depends(session)):
    r = s["last"]
    if not r:
        raise HTTPException(404, "Analyze an image first.")
    css, pdf, pic = getSampleStyleSheet(), io.BytesIO(), io.BytesIO()
    r["image"].convert("RGB").save(pic, "PNG")
    w, h = r["image"].size
    k = min(300 / w, 300 / h)
    story = [Paragraph("LUMINA CXR screening report", css["Title"]), Paragraph(r["when"], css["Normal"]),
             Spacer(1, 12), PdfImage(pic, w * k, h * k), Spacer(1, 12),
             *[Paragraph(f"{escape(n)}: {v:.1%}", css["Heading3"]) for n, v in r["probs"].items()],
             Spacer(1, 12), Paragraph(NOTE, css["Italic"])]
    SimpleDocTemplate(pdf).build(story)
    return Response(pdf.getvalue(), media_type="application/pdf",
                    headers={"Content-Disposition": "attachment; filename=lumina-report.pdf"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))

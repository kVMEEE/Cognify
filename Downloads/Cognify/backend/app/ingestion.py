import csv
import io
import re
import zipfile
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from .config import settings
from .schemas import KnowledgeDocument, Source, Topic, Concept, Chunk, uid
from .security import scan
from .llm import structured
from .topics import topic_label
from .knowledge import semantic_normalize
from .document_intelligence import Block,parse_docling

EXTENSIONS = {".pdf", ".docx", ".pptx", ".png", ".jpg", ".jpeg", ".webp", ".csv", ".xlsx", ".html", ".htm", ".md", ".txt"}
PDF_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-parser")


def validate_file(filename: str, content: bytes):
    ext = Path(filename).suffix.lower()
    if ext not in EXTENSIONS:
        raise ValueError("Unsupported file format")
    if not content or len(content) > settings.max_upload_mb * 1024 * 1024:
        raise ValueError("File is empty or exceeds upload limit")
    import filetype
    detected=filetype.guess(content)
    if ext==".pdf" and (detected is None or detected.extension!="pdf"):
        raise ValueError("PDF MIME signature does not match the supplied filename")
    if ext in {".png",".jpg",".jpeg",".webp"} and (detected is None or detected.mime not in {"image/png","image/jpeg","image/webp"}):
        raise ValueError("Image MIME signature does not match the supplied filename")
    if ext == ".pdf" and not content.startswith(b"%PDF-"):
        raise ValueError("PDF signature does not match extension")
    if ext in {".docx", ".pptx", ".xlsx"}:
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if sum(i.file_size for i in archive.infolist()) > 100 * 1024 * 1024:
                    raise ValueError("Expanded document is too large")
                required = {".docx": "word/document.xml", ".pptx": "ppt/presentation.xml", ".xlsx": "xl/workbook.xml"}[ext]
                if required not in archive.namelist():
                    raise ValueError("Office document signature mismatch")
        except zipfile.BadZipFile as e:
            raise ValueError("Invalid Office archive") from e
    return ext


def ocr_image(image):
    if settings.vision_model and not settings.offline_mode:
        import base64
        from pydantic import BaseModel
        class Transcription(BaseModel):
            text: str
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        return structured("vision", Transcription, {"task":"Transcribe the attached learning material"}, model_override=settings.vision_model, image_url="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()).text
    if settings.ocr_engine == "paddle":
        import numpy as np
        from paddleocr import PaddleOCR
        results = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False).predict(np.array(image.convert("RGB")))
        return "\n".join(text for result in results for text in result["rec_texts"])
    try:
        import pytesseract
        return pytesseract.image_to_string(image,timeout=60)
    except Exception as e:
        raise ValueError("OCR requires the Tesseract executable installed on PATH; retain the original for manual review") from e


def parse_pdf(path):
    import pymupdf as fitz
    from PIL import Image
    blocks, visuals = [], []
    with fitz.open(path) as doc:
        if doc.page_count > 500:
            raise ValueError("PDF exceeds 500-page limit")
        for number, page in enumerate(doc, 1):
            text = page.get_text()
            if len(text.strip()) < 20:
                pixels = page.rect.width * page.rect.height
                if pixels <= 0 or pixels > 25_000_000:
                    raise ValueError("Scanned page dimensions exceed processing limits")
                scale = min(2, (25_000_000 / pixels) ** .5)
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
                text = ocr_image(Image.open(io.BytesIO(pix.tobytes("png"))))
                visuals.append({"page": number, "kind": "scanned_page", "original_ref": path.name, "requires_review": True})
                blocks.append(Block(number,text,"ocr",None,path.name,[page.rect.width,page.rect.height]))
            else:
                for block in page.get_text("blocks"):
                    if len(block)>4 and str(block[4]).strip():
                        blocks.append(Block(number,str(block[4]),"text",list(map(float,block[:4])),None,[page.rect.width,page.rect.height]))
            if page.get_images():
                visuals.append({"page":number,"kind":"figure","original_ref":path.name,"requires_review":True})
        page_count=len(doc)
    return blocks, visuals,page_count


def parse(path: Path, ext: str,report=None):
    report=report if report is not None else {}
    blocks, tables, visuals = [], [], []
    if settings.use_docling and ext in {".pdf", ".docx", ".pptx"}:
        try:
            blocks,tables,visuals,metadata=parse_docling(path)
            if sum(len(t) for _,t in blocks)>settings.max_extracted_chars:
                raise ValueError("Extracted content exceeds processing limit")
            report.update(metadata)
            return blocks,tables,visuals
        except Exception as error:
            report["parser_warning"]="Docling could not complete this format; a specialized parser was used ("+type(error).__name__+")."
            blocks,tables,visuals=[],[],[]
    report["parser"]="specialized"
    if ext == ".pdf":
        # Keep all fallback PDF operations on one serialized worker.
        blocks, visuals,page_count = PDF_WORKER.submit(copy_context().run, parse_pdf, path).result()
        report["page_count"]=page_count
    elif ext == ".docx":
        from docx import Document
        doc = Document(path)
        blocks = [(1, p.text) for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            rows = [[c.text for c in r.cells] for r in table.rows]
            tables.append({"page": 1, "rows": rows})
            blocks.append((1, "\n".join(" | ".join(r) for r in rows)))
    elif ext == ".pptx":
        from pptx import Presentation
        for page, slide in enumerate(Presentation(path).slides, 1):
            for shape in slide.shapes:
                if shape.has_text_frame:
                    blocks.append((page, shape.text))
                if shape.has_table:
                    rows = [[c.text for c in r.cells] for r in shape.table.rows]
                    tables.append({"page": page, "rows": rows})
                    blocks.append((page, "\n".join(" | ".join(r) for r in rows)))
    elif ext == ".xlsx":
        from openpyxl import load_workbook
        workbook = load_workbook(path, read_only=True, data_only=False)
        try:
            for page, sheet in enumerate(workbook, 1):
                rows = []
                for idx, row in enumerate(sheet.iter_rows(values_only=True)):
                    if idx >= 10000:
                        raise ValueError("Sheet exceeds 10,000-row limit")
                    rows.append(["" if x is None else str(x) for x in row])
                tables.append({"page": page, "sheet": sheet.title, "rows": rows})
                blocks.append((page, sheet.title + "\n" + "\n".join(" | ".join(r) for r in rows)))
        finally:
            workbook.close()
    elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
        from PIL import Image
        with Image.open(path) as image:
            if image.width * image.height > 25_000_000:
                raise ValueError("Image exceeds 25-megapixel processing limit")
            if image.format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError("Image signature mismatch")
            blocks = [Block(1,ocr_image(image),"image",None,path.name)]
        visuals.append({"page": 1, "kind": "image", "original_ref": path.name, "requires_review": True})
    else:
        text = path.read_text(encoding="utf-8-sig")
        if "\x00" in text:
            raise ValueError("Binary content supplied as text")
        if ext in {".html", ".htm"}:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(text, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            text = soup.get_text("\n")
        elif ext == ".csv":
            rows = list(csv.reader(io.StringIO(text)))
            tables.append({"page": 1, "rows": rows})
            text = "\n".join(" | ".join(r) for r in rows)
        elif ext == ".md":
            from markdown_it import MarkdownIt
            from bs4 import BeautifulSoup
            text = BeautifulSoup(MarkdownIt().render(text), "html.parser").get_text("\n")
        blocks = [(1, b) for b in re.split(r"\n\s*\n", text) if b.strip()]
    if sum(len(t) for _, t in blocks) > settings.max_extracted_chars:
        raise ValueError("Extracted content exceeds processing limit")
    return blocks, tables, visuals


def ingest(filename, content, kb_id,owner=None):
    ext = validate_file(filename, content)
    doc_id = uid("doc")
    path = settings.data_dir / "originals" / (doc_id + ext)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    try:
        report={}
        blocks, tables, visuals = parse(path, ext,report)
        sources = []
        for block in blocks:
            page,text=block
            text = re.sub(r"[ \t]+", " ", text).strip()
            if not text:
                continue
            scan(text)
            words = text.split()
            for i in range(0, len(words), 500):
                sources.append(Source(source_id=uid("src"), page=page, block_id=uid("block"), text=" ".join(words[i:i+500]),kind=getattr(block,"kind","text"),bbox=getattr(block,"bbox",None),original_ref=getattr(block,"original_ref",None),page_size=getattr(block,"page_size",None)))
        if not sources:
            raise ValueError("No readable content was extracted")
        subject = Path(filename).stem.replace("_", " ")
        topics = []
        chunks = []
        for source in sources:
            tid = uid("topic")
            name = topic_label(source.text, fallback=subject)
            topics.append(Topic(topic_id=tid, name=name, concepts=[Concept(concept_id=uid("concept"), name=name, definition=source.text, source_refs=[source.source_id])]))
        # Chunk exact source words with a 75-word overlap. Source IDs survive boundaries.
        words_with_refs = [(word, source.source_id, topic.topic_id) for source, topic in zip(sources, topics) for word in source.text.split()]
        for start in range(0, len(words_with_refs), 425):
            window = words_with_refs[start:start+500]
            chunks.append(Chunk(chunk_id=uid("chunk"), text=" ".join(w[0] for w in window), topic_id=window[0][2], source_refs=list(dict.fromkeys(w[1] for w in window))))
            if start + 500 >= len(words_with_refs):
                break
        document = KnowledgeDocument(document_id=doc_id, knowledge_base_id=kb_id, metadata={"filename": Path(filename).name, "format": ext[1:], "language": "und", "page_count": max(s.page for s in sources), "original_path": path.name, "normalization": "structural" if settings.offline_mode else "semantic", "page_note": "DOCX page numbers are structural placeholders; pagination is not available." if ext == ".docx" else ""}, subject=subject, topics=topics, sources=sources, chunks=chunks, tables=tables, visual_elements=visuals)
        document.metadata["sha256"]=hashlib.sha256(content).hexdigest()
        document.metadata["size_bytes"]=len(content)
        document.metadata.update(report)
        if not settings.offline_mode:
            document=semantic_normalize(document,owner)
        else:
            document.metadata["index_profile"]={"neural":False,"embedding_model":"diagnostic-hash"}
        return document
    except Exception:
        path.unlink(missing_ok=True)
        raise

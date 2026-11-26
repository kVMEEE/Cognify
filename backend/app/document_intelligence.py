"""Docling structural parsing with tables, figure assets and real page locations."""
from dataclasses import dataclass
from pathlib import Path
from .config import settings


@dataclass
class Block:
    page:int
    text:str
    kind:str="text"
    bbox:list[float]|None=None
    original_ref:str|None=None
    page_size:list[float]|None=None

    def __iter__(self):
        yield self.page
        yield self.text


def location(document,item):
    provenance=getattr(item,"prov",[])
    if not provenance:
        return 1,None,None
    prov=provenance[0]
    page=prov.page_no
    page_object=document.pages.get(page)
    size=getattr(page_object,"size",None)
    dimensions=[float(size.width),float(size.height)] if size else None
    box=getattr(prov,"bbox",None)
    if box is None:
        return page,None,dimensions
    left,right=sorted([float(box.l),float(box.r)])
    top,bottom=sorted([float(box.t),float(box.b)])
    if "BOTTOM" in str(getattr(box,"coord_origin","")).upper() and dimensions:
        top,bottom=dimensions[1]-bottom,dimensions[1]-top
    return page,[left,top,right,bottom],dimensions


def parse_docling(path:Path):
    from docling.document_converter import DocumentConverter,PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    options=PdfPipelineOptions()
    options.do_ocr=True
    options.generate_picture_images=True
    converter=DocumentConverter(format_options={InputFormat.PDF:PdfFormatOption(pipeline_options=options)})
    converted=converter.convert(str(path))
    document=converted.document
    blocks,tables,visuals=[],[],[]
    for item,_ in document.iterate_items():
        label=str(getattr(item,"label","")).lower().rsplit(".",1)[-1]
        page,bbox,page_size=location(document,item)
        text=getattr(item,"text","")
        if label=="table":
            frame=item.export_to_dataframe(doc=document).fillna("").astype(str)
            rows=[list(map(str,frame.columns))]+frame.values.tolist()
            tables.append({"page":page,"rows":rows,"bbox":bbox})
            text="\n".join(" | ".join(row) for row in rows)
        if label=="picture":
            asset=None
            image=item.get_image(document)
            if image is not None:
                folder=settings.data_dir/"visuals"
                folder.mkdir(parents=True,exist_ok=True)
                file=folder/f"{path.stem}_{len(visuals)+1}.png"
                image.save(file,"PNG")
                asset=file.relative_to(settings.data_dir).as_posix()
                if settings.vision_model and not settings.offline_mode:
                    from .ingestion import ocr_image
                    text=ocr_image(image)
            caption=item.caption_text(document) if hasattr(item,"caption_text") else ""
            text=text or caption
            visuals.append({"page":page,"kind":"figure","bbox":bbox,"original_ref":asset or path.name,"requires_review":True,"interpretation":"vision" if text and settings.vision_model else "caption_only"})
            if text:
                blocks.append(Block(page,text,"figure",bbox,asset or path.name,page_size))
            continue
        if text:
            blocks.append(Block(page,text,label,bbox,None,page_size))
    if not blocks:
        raise ValueError("Docling extracted no readable educational blocks")
    return blocks,tables,visuals,{"parser":"docling","page_count":len(document.pages) or max(b.page for b in blocks)}

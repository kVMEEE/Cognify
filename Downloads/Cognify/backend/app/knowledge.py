"""Semantic normalization and token-based indexing with stable source provenance."""
import re
import hashlib
import json
from pydantic import BaseModel, Field
from .config import settings
from .schemas import Topic, Chunk, KnowledgeDocument, EvidenceVerdict, uid
from .llm import structured


class Semantics(BaseModel):
    subject: str
    language: str = Field(default="und",min_length=2,max_length=35)
    topics: list[Topic] = Field(min_length=1)


def chunks_for(document):
    full="\n\n".join(s.text for s in document.sources)
    spans=[]
    offset=0
    for source in document.sources:
        spans.append((offset,offset+len(source.text),source.source_id))
        offset+=len(source.text)+2
    if settings.use_neural_retrieval:
        from .retrieval import encoder
        offsets=encoder().tokenizer(full,add_special_tokens=False,return_offsets_mapping=True,truncation=False)["offset_mapping"]
    else:
        offsets=[(m.start(),m.end()) for m in re.finditer(r"\w+|[^\w\s]",full)]
    if not offsets:
        raise ValueError("No indexable source tokens")
    size=settings.chunk_tokens
    step=size-settings.chunk_overlap_tokens
    if step<=0:
        raise ValueError("Chunk overlap must be smaller than chunk size")
    result=[]
    for first in range(0,len(offsets),step):
        window=offsets[first:first+size]
        start,end=window[0][0],window[-1][1]
        refs=[source for left,right,source in spans if left<end and right>start]
        topic=next((t for t in document.topics if any(set(c.source_refs)&set(refs) for c in t.concepts)),document.topics[0])
        result.append(Chunk(chunk_id=uid("chunk"),text=full[start:end],topic_id=topic.topic_id,source_refs=refs,token_count=len(window)))
        if first+size>=len(offsets):
            break
    return result


def semantic_normalize(document,owner=None):
    from . import store
    from .llm import PROMPTS
    profile=document.document_id+settings.model_efficient+settings.model_advanced+(PROMPTS/"extraction.yaml").read_text()+(PROMPTS/"extraction_validator.yaml").read_text()+json.dumps([s.model_dump() for s in document.sources],sort_keys=True)
    identity=hashlib.sha256(profile.encode()).hexdigest()[:32]
    topics=[]
    for first in range(0,len(document.sources),12):
        batch=document.sources[first:first+12]
        known={s.source_id for s in batch}
        def validate(value):
            if len({t.topic_id for t in value.topics})!=len(value.topics):
                raise ValueError("Extraction has duplicate topic IDs")
            for topic in value.topics:
                if not topic.concepts:
                    raise ValueError("An educational topic must contain supported concepts")
                for concept in topic.concepts:
                    if not set(concept.source_refs)<=known:
                        raise ValueError("Extraction invented source references")
            verdict=structured("extraction_validator",EvidenceVerdict,{"extraction":value.model_dump(),"sources":[s.model_dump() for s in batch]},tier="advanced")
            if not verdict.supported:
                raise ValueError("Unsupported educational extraction: "+verdict.feedback)
        cache_id=f"normalize_{identity}_{first}"
        cached=store.get(cache_id,owner,"normalization") if owner else None
        extracted=Semantics.model_validate(cached) if cached else structured("extraction",Semantics,{"sources":[s.model_dump() for s in batch],"document_subject":document.subject},validator=validate)
        if owner and not cached:
            store.put(cache_id,"normalization",owner,document.knowledge_base_id,extracted.model_dump())
        if first==0:
            document.subject=extracted.subject
            document.metadata["language"]=extracted.language
        for topic in extracted.topics:
            topic.topic_id=uid("topic")
            for concept in topic.concepts:
                concept.concept_id=uid("concept")
        topics.extend(extracted.topics)
    document.topics=topics
    document.chunks=chunks_for(document)
    document.metadata["normalization"]="semantic"
    document.metadata["index_profile"]={"neural":settings.use_neural_retrieval,"embedding_model":settings.embedding_model,"chunk_tokens":settings.chunk_tokens,"overlap_tokens":settings.chunk_overlap_tokens}
    return KnowledgeDocument.model_validate(document.model_dump())

"""Download and exercise the specified CPU embedding and reranking models."""
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"backend"))

from app.config import settings
from app.retrieval import encoder,reranker

print("Loading embedding model: "+settings.embedding_model,flush=True)
vector=encoder().encode(["A resolver caches DNS records until their TTL expires."],normalize_embeddings=True)
print("Embedding dimensions: "+str(vector.shape[1]),flush=True)
print("Loading reranker: "+settings.reranker_model,flush=True)
scores=reranker().predict([("When does a cached hostname mapping expire?","DNS TTL specifies how long a resolver caches a record."),("When does a cached hostname mapping expire?","Photosynthesis converts sunlight into energy.")])
if float(scores[0])<=float(scores[1]):
    raise RuntimeError("Reranker failed the semantic relevance check")
print("Real neural model check passed: relevant context outranks unrelated context.",flush=True)

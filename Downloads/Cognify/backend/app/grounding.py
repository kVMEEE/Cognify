"""Evidence sufficiency, synthesis contracts, and independent per-claim verification."""
import re
from .schemas import Answer, Answerability, ClaimReport
from .llm import structured


def context(evidence):
    sources={}
    for chunk in evidence:
        for source in chunk["sources"]:
            sources[source["source_id"]]={**source,"filename":chunk["filename"],"document_id":chunk["document_id"]}
    return sources


def validate_citations(answer, sources):
    refs=set(answer.source_refs)
    inline=set(re.findall(r"\[(src_[^\]\s]+)\]",answer.answer))
    if not refs <= sources.keys() or (answer.supported and (not refs or inline!=refs)):
        raise ValueError("Answer failed citation validation")
    if answer.supported:
        claims={c.claim_id:c for c in answer.claims}
        if not claims or len(claims)!=len(answer.claims):
            raise ValueError("Every factual answer needs unique, source-attributed claims")
        if {ref for claim in answer.claims for ref in claim.source_refs} != refs:
            raise ValueError("Claim citations must account for every answer source")
        if any(not set(c.source_refs) <= refs for c in answer.claims):
            raise ValueError("A claim cites unavailable evidence")


def normalize(text):
    return " ".join(text.split())


def validate_report(report, answer, sources):
    claims={c.claim_id:c for c in answer.claims}
    if {c.claim_id for c in report.checks}!=claims.keys() or len(report.checks)!=len(claims):
        raise ValueError("Verifier must check every generated claim exactly once")
    for check in report.checks:
        allowed=set(claims[check.claim_id].source_refs)
        if not set(check.source_refs)<=allowed:
            raise ValueError("Verifier invented evidence for a claim")
        if check.supported:
            if not check.source_refs or not check.evidence_quote.strip():
                raise ValueError("Supported claims require quoted evidence")
            combined=" ".join(sources[r]["text"] for r in check.source_refs)
            if normalize(check.evidence_quote) not in normalize(combined):
                raise ValueError("Verifier evidence quote is not present in cited source text")


def grounded_answer(query,evidence,assessment_context=None,tier="efficient"):
    sources=context(evidence)
    def validate_answerability(decision):
        if not set(decision.relevant_source_refs)<=sources.keys() or (decision.supported and not decision.relevant_source_refs):
            raise ValueError("Answerability must reference actual supporting sources")
    decision=structured("answerability",Answerability,{"query":query,"assessment_questions":assessment_context or [],"sources":list(sources.values())},validator=validate_answerability)
    if not decision.supported:
        return Answer(answer="The knowledge base does not provide enough evidence to answer this question.",source_refs=[],supported=False),{"supported":False,"reason":decision.reason,"missing_information":decision.missing_information},0
    selected={r:sources[r] for r in decision.relevant_source_refs}
    feedback=""
    for attempt in range(3):
        answer=structured("qa",Answer,{"query":query,"assessment_questions":assessment_context or [],"sources":list(selected.values()),"correction_feedback":feedback},tier=tier,validator=lambda a:validate_citations(a,selected))
        if not answer.supported:
            return answer,{"supported":False,"reason":"Generation abstained"},attempt
        report=structured("claim_verifier",ClaimReport,{"query":query,"answer":answer.model_dump(),"sources":list(selected.values())},tier="advanced",validator=lambda r:validate_report(r,answer,selected))
        failed=[c for c in report.checks if not c.supported]
        if report.complete and not report.unlisted_claims and not failed:
            return answer,{"supported":True,"claims_verified":len(report.checks),"claim_count":len(answer.claims),"checks":[c.model_dump() for c in report.checks]},attempt
        feedback="; ".join([c.feedback for c in failed]+["Unverified facts: "+claim for claim in report.unlisted_claims]+([] if report.complete else ["The verifier found incomplete claim coverage."]))
    return Answer(answer="I could not verify a fully source-supported answer within the correction limit.",source_refs=[],supported=False),{"supported":False,"reason":"Claim verification failed","feedback":feedback},2

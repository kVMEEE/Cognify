from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, Field, model_validator


def uid(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


class Source(BaseModel):
    source_id: str
    page: int = Field(ge=1)
    block_id: str
    text: str
    kind: str = "text"
    bbox: list[float] | None = None
    original_ref: str | None = None
    page_size: list[float] | None = None


class Concept(BaseModel):
    concept_id: str
    name: str
    definition: str
    examples: list[str] = []
    formulas: list[str] = []
    source_refs: list[str] = Field(min_length=1)


class Topic(BaseModel):
    topic_id: str
    name: str
    subtopics: list[str] = []
    concepts: list[Concept]
    relationships: list[dict[str, str]] = []


class Chunk(BaseModel):
    chunk_id: str
    text: str
    topic_id: str
    source_refs: list[str] = Field(min_length=1)
    token_count: int | None = None


class KnowledgeDocument(BaseModel):
    schema_version: str = "1.0"
    document_id: str
    knowledge_base_id: str
    metadata: dict
    subject: str
    topics: list[Topic]
    tables: list[dict] = []
    visual_elements: list[dict] = []
    sources: list[Source]
    chunks: list[Chunk]

    @model_validator(mode="after")
    def references(self):
        source_ids = {s.source_id for s in self.sources}
        topic_ids = {t.topic_id for t in self.topics}
        for items, key in ((self.sources, "source_id"), (self.topics, "topic_id"), (self.chunks, "chunk_id")):
            ids = [getattr(x, key) for x in items]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate canonical IDs")
        for chunk in self.chunks:
            if chunk.topic_id not in topic_ids or not set(chunk.source_refs) <= source_ids:
                raise ValueError("Invalid chunk references")
        for topic in self.topics:
            for concept in topic.concepts:
                if not set(concept.source_refs) <= source_ids:
                    raise ValueError("Invalid concept references")
        return self


class Classification(BaseModel):
    intent: Literal["KNOWLEDGE_QA", "GENERATE_ASSESSMENT", "MODIFY_ASSESSMENT", "EXPLAIN_ANSWER", "GENERAL_CONVERSATION", "OUT_OF_DOMAIN", "UNSUPPORTED"]
    confidence: float = Field(ge=0, le=1)
    complexity: Literal["simple", "complex"] = "simple"
    requires_retrieval: bool = True
    requires_clarification: bool = False


class AssessmentConfig(BaseModel):
    subject: str = Field(min_length=1, max_length=200)
    total_marks: int = Field(default=50, ge=1, le=1000)
    question_count: int = Field(default=10, ge=1, le=50)
    duration_minutes: int = Field(default=60, ge=1, le=600)
    difficulty: Literal["balanced", "easy", "medium", "hard"] = "balanced"
    question_types: list[Literal["mcq", "short_answer", "long_answer"]] = Field(default=["mcq", "short_answer", "long_answer"], min_length=1)
    topics: list[str] = []

    @model_validator(mode="after")
    def feasible(self):
        if self.total_marks < self.question_count:
            raise ValueError("Each question needs at least one mark")
        if len(self.question_types) != len(set(self.question_types)):
            raise ValueError("Question types must be unique")
        return self


class Slot(BaseModel):
    question_id: str
    type: Literal["mcq", "short_answer", "long_answer"]
    marks: int = Field(ge=1)
    topic: str
    difficulty: Literal["easy", "medium", "hard"]
    bloom_level: Literal["remember", "understand", "apply", "analyze", "evaluate", "create"]


class Calculation(BaseModel):
    expression: str = Field(max_length=200)
    expected_result: float


class Question(Slot):
    question: str = Field(min_length=10)
    options: list[str] = []
    correct_answer_index: int | None = None
    answer: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    source_refs: list[str] = Field(min_length=1)
    calculation: Calculation | None = None

    @model_validator(mode="after")
    def mcq(self):
        if self.type == "mcq" and (len(self.options) != 4 or len(set(self.options)) != 4 or self.correct_answer_index not in range(4)):
            raise ValueError("MCQ needs four distinct options and a valid answer index")
        if self.type == "mcq" and self.answer != self.options[self.correct_answer_index]:
            raise ValueError("MCQ answer must equal the selected option")
        if self.type != "mcq" and (self.options or self.correct_answer_index is not None):
            raise ValueError("Only multiple-choice questions may have options or an answer index")
        if self.calculation:
            import math
            from .validation import arithmetic_value
            try:
                value = arithmetic_value(self.calculation.expression)
            except (ValueError, SyntaxError) as error:
                raise ValueError("Invalid numerical verification expression") from error
            if not math.isclose(value, self.calculation.expected_result, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("Numerical result does not match deterministic calculation")
        return self


class Verdict(BaseModel):
    passed: bool
    failed_question_ids: list[str] = []
    feedback: str = ""


class EvidenceVerdict(BaseModel):
    supported: bool
    feedback: str = ""


class AnswerClaim(BaseModel):
    claim_id: str
    text: str = Field(min_length=1)
    source_refs: list[str] = Field(min_length=1)


class Answer(BaseModel):
    answer: str
    source_refs: list[str]
    supported: bool
    claims: list[AnswerClaim] = []


class Answerability(BaseModel):
    supported: bool
    relevant_source_refs: list[str]
    reason: str
    missing_information: list[str] = []


class ClaimCheck(BaseModel):
    claim_id: str
    supported: bool
    source_refs: list[str]
    evidence_quote: str = Field(max_length=1200)
    feedback: str = ""


class ClaimReport(BaseModel):
    complete: bool
    checks: list[ClaimCheck]
    unlisted_claims: list[str] = []


class QuestionQuality(BaseModel):
    question_id: str
    factual_correctness: float = Field(ge=0,le=1)
    answer_correctness: float = Field(ge=0,le=1)
    difficulty_alignment: float = Field(ge=0,le=1)
    clarity: float = Field(ge=0,le=1)
    feedback: str


class AssessmentQuality(BaseModel):
    questions: list[QuestionQuality]
    duplicate_question_ids: list[str] = []


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    assessment_config: AssessmentConfig | None = None
    assessment_id: str | None = None


class Revision(BaseModel):
    instructions: str = Field(min_length=1, max_length=4000)
    question_ids: list[str] = Field(min_length=1)

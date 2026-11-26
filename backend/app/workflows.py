import re
import time
from contextvars import ContextVar
from functools import wraps
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import TypedDict
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from .schemas import Classification, AssessmentConfig, Slot, Question, Verdict, Answer, AssessmentQuality, uid
from .config import settings
from .security import scan
from .retrieval import retrieve, tokens, evidence_for_sources
from .llm import structured, calls
from . import store
from .answering import extractive_answer
from .topics import assessment_catalog, meaningful_name
from .intelligence import require_intelligence, IntelligenceUnavailable
from .grounding import grounded_answer, context as evidence_context
from .enrichment import require_knowledge
from .observability import observation

node_timings: ContextVar[list | None] = ContextVar("node_timings", default=None)


def measured(name, fn):
    @wraps(fn)
    def wrapped(state):
        start = time.perf_counter()
        try:
            from . import jobs
            job_id=jobs.CURRENT_JOB.get()
            if job_id:
                jobs.update(job_id,state["owner"],stage=name)
            return fn(state)
        finally:
            measurements = node_timings.get()
            if measurements is not None:
                measurements.append({"node": name, "latency_ms": round((time.perf_counter()-start)*1000)})
    return wrapped


class WorkflowState(TypedDict, total=False):
    request_id: str
    knowledge_base_id: str
    owner: str
    user_query: str
    intent: str
    confidence: float
    selected_model: str
    retrieved_chunks: list
    assessment_plan: list
    generated_questions: list
    evaluation_results: dict
    validation_errors: list
    retry_count: int
    final_response: dict
    config: dict
    classification: dict
    assessment_id: str
    target_assessment_id: str
    parent_assessment_id: str
    topic_evidence: dict
    qa_retry_count: int
    grounding: dict
    planning_steps: list


class Plan(BaseModel):
    slots: list[Slot]
    evidence_requests: list[dict[str,str]] = []


class AssessmentRequest(BaseModel):
    configuration: AssessmentConfig | None
    clarification: str = ""


def classify(query):
    if not settings.offline_mode:
        return structured("classification", Classification, {"query": query}, tier="classifier")
    q = query.lower()
    if re.fullmatch(r"\s*(hi|hello|hey|thanks|thank you)[!?.\s]*", q):
        intent = "GENERAL_CONVERSATION"
    elif re.search(r"\b(modify|revise|replace|change)\b", q):
        intent = "MODIFY_ASSESSMENT"
    elif re.search(r"\b(generate|create|make|build)\b.{0,50}\b(assessment|quiz|exam|questions|test|paper)\b", q):
        intent = "GENERATE_ASSESSMENT"
    elif "explain" in q and "answer" in q:
        intent = "EXPLAIN_ANSWER"
    elif re.search(r"\b(weather|stock price|book a flight)\b", q):
        intent = "OUT_OF_DOMAIN"
    else:
        intent = "KNOWLEDGE_QA"
    return Classification(intent=intent, confidence=0.8, complexity="complex" if len(query.split()) > 35 else "simple", requires_retrieval=intent not in {"GENERAL_CONVERSATION", "OUT_OF_DOMAIN", "UNSUPPORTED"})


def guard(state):
    scan(state["user_query"])
    if state.get("config"):
        scan(state["config"]["subject"] + " " + " ".join(state["config"].get("topics", [])))
    return {"retry_count": state.get("retry_count", 0)}


def intent_node(state):
    classification = Classification(intent="GENERATE_ASSESSMENT", confidence=1, complexity="complex") if state.get("config") else classify(state["user_query"])
    return {"intent": classification.intent, "confidence": classification.confidence, "classification": classification.model_dump(), "selected_model": "offline-extractive" if settings.offline_mode else (settings.model_advanced if classification.complexity == "complex" else settings.model_efficient)}


def route(state):
    if state["classification"].get("requires_clarification") or state["confidence"] < 0.6:
        return "clarify"
    if state["intent"] == "MODIFY_ASSESSMENT" and state.get("target_assessment_id"):
        return "revise_plan"
    return {"GENERATE_ASSESSMENT": "plan", "KNOWLEDGE_QA": "answer", "EXPLAIN_ANSWER": "answer"}.get(state["intent"], "template")


def selected_questions(paper, query):
    indexes = [int(n) for n in re.findall(r"\b(?:question|answer)\s*#?\s*(\d+)\b", query, re.I)]
    if any(i < 1 or i > len(paper["questions"]) for i in indexes):
        raise ValueError("Requested question number is out of range")
    return [paper["questions"][i-1] for i in dict.fromkeys(indexes)] if indexes else paper["questions"]


def target_paper(state):
    paper = store.get(state["target_assessment_id"], state["owner"], "assessment")
    if not paper or paper["knowledge_base_id"] != state["knowledge_base_id"]:
        raise ValueError("Assessment does not belong to this knowledge base")
    return paper


def revision_plan(state):
    paper = target_paper(state)
    selected = selected_questions(paper, state["user_query"])
    return {"assessment_id":uid("assessment"), "parent_assessment_id":paper["assessment_id"], "config":paper["config"], "assessment_plan":[Slot.model_validate(q).model_dump() for q in paper["questions"]], "generated_questions":[{**q,"evidence":[]} for q in paper["questions"]], "evaluation_results":{"failed_question_ids":[q["question_id"] for q in selected],"feedback":state["user_query"]}}


def clarify(state):
    return {"final_response": {"status": "clarification_required", "answer": "Please specify your subject, desired question types, question count and total marks."}}


def template(state):
    if state["intent"] == "GENERAL_CONVERSATION":
        message = "Hello! Upload learning materials, ask a source-grounded question, or generate an assessment."
    elif state["intent"] == "MODIFY_ASSESSMENT":
        message = "Open an existing assessment and select the questions to revise."
    else:
        message = "Cognify supports questions and assessments based on your uploaded learning materials."
    return {"final_response": {"status": "supported_capabilities", "answer": message}}


def source_cards(evidence, refs):
    cards = {}
    for chunk in evidence:
        for source in chunk["sources"]:
            if source["source_id"] in refs:
                cards[source["source_id"]] = {**source, "filename": chunk["filename"], "document_id": chunk["document_id"]}
    return list(cards.values())


def answer_node(state):
    require_knowledge(state["knowledge_base_id"],state["owner"])
    query = state["user_query"]
    assessment_context = []
    if state["intent"] == "EXPLAIN_ANSWER" and state.get("target_assessment_id"):
        assessment_context = selected_questions(target_paper(state), query)
        query += " " + " ".join(q["question"] + " " + q["topic"] for q in assessment_context)
    evidence = retrieve(query, state["knowledge_base_id"], state["owner"])
    if not evidence:
        return {"final_response": {"status": "insufficient_knowledge", "answer": "The knowledge base does not contain enough evidence to answer this question.", "sources": []}, "retrieved_chunks": []}
    for chunk in evidence:
        scan(chunk["text"])
    allowed = {s for e in evidence for s in e["source_refs"]}
    if settings.offline_mode:
        answer = extractive_answer(query, evidence)
        grounding={"supported":answer.supported,"method":"diagnostic_excerpts"}
        corrections=0
    else:
        tier = "advanced" if state["classification"]["complexity"] == "complex" else "efficient"
        answer,grounding,corrections = grounded_answer(state["user_query"],evidence,assessment_context,tier)
    inline_refs = set(re.findall(r"\[(src_[^\]\s]+)\]", answer.answer))
    if not set(answer.source_refs) <= allowed or (answer.supported and (not answer.source_refs or inline_refs != set(answer.source_refs))):
        raise ValueError("Answer failed citation validation")
    scan(answer.answer)
    return {"retrieved_chunks": evidence,"qa_retry_count":corrections,"grounding":grounding, "final_response": {"status": "answered" if answer.supported else "insufficient_knowledge", "answer": answer.answer if answer.supported else "The available evidence does not support a verified answer.", "sources": source_cards(evidence, answer.source_refs) if answer.supported else [],"claims":[c.model_dump() for c in answer.claims],"grounding":grounding}}


def validate_plan(slots, config, available_topics=None):
    if len(slots) != config.question_count or sum(s.marks for s in slots) != config.total_marks:
        raise ValueError("Blueprint count or marks do not match requirements")
    if len({s.question_id for s in slots}) != len(slots):
        raise ValueError("Blueprint has duplicate question IDs")
    for slot in slots:
        if not meaningful_name(slot.topic) or (available_topics is not None and slot.topic not in available_topics):
            raise ValueError("Blueprint contains a topic without supporting evidence")
        if slot.type not in config.question_types or (config.difficulty != "balanced" and slot.difficulty != config.difficulty):
            raise ValueError("Blueprint violates requested types or difficulty")
    if config.topics and not set(config.topics) <= {s.topic for s in slots}:
        raise ValueError("Blueprint does not cover requested topics")


def plan_node(state):
    require_knowledge(state["knowledge_base_id"],state["owner"])
    supplied = state.get("config")
    if not supplied and not settings.offline_mode:
        documents=store.listing("document",state["owner"],state["knowledge_base_id"])
        parsed=structured("requirements",AssessmentRequest,{"request":state["user_query"],"available_subjects":list(dict.fromkeys(d["subject"] for d in documents))})
        if parsed.configuration is None:
            return {"assessment_plan":[],"final_response":{"status":"clarification_required","answer":parsed.clarification or "Please clarify the assessment subject and requirements."}}
        supplied=parsed.configuration.model_dump()
    if not supplied:
        request = state["user_query"]
        count = re.search(r"\b(\d+)\s+(?:[a-z]+\s+)?questions?\b", request, re.I)
        marks = re.search(r"\b(\d+)\s+marks?\b", request, re.I)
        minutes = re.search(r"\b(\d+)\s+minutes?\b", request, re.I)
        supplied = {"subject": request[:200], "question_count": int(count[1]) if count else 10, "total_marks": int(marks[1]) if marks else 50, "duration_minutes": int(minutes[1]) if minutes else 60}
    config = AssessmentConfig.model_validate(supplied)
    documents = store.listing("document", state["owner"], state["knowledge_base_id"])
    if not documents:
        return {"assessment_plan": [], "final_response": {"status": "insufficient_knowledge", "answer": "Upload learning materials before generating an assessment."}}
    if not retrieve(config.subject, state["knowledge_base_id"], state["owner"]):
        return {"assessment_plan": [], "final_response": {"status": "insufficient_knowledge", "answer": "The uploaded materials do not support the requested subject."}}
    catalog = assessment_catalog(documents, config.subject)
    if config.topics:
        all_catalog = assessment_catalog(documents, " ".join(d["subject"] for d in documents))
        for requested in config.topics:
            if not meaningful_name(requested):
                raise ValueError(f"Topic {requested!r} is not meaningful. Enter a topic such as DNS or machine learning.")
            matches = retrieve(requested, state["knowledge_base_id"], state["owner"])
            refs = {r for chunk in matches for r in chunk["source_refs"]}
            educational_refs = {r for refs in all_catalog.values() for r in refs}
            refs &= educational_refs
            if not settings.use_neural_retrieval:
                refs &= {s["source_id"] for chunk in matches for s in chunk["sources"] if set(tokens(requested)) & set(tokens(s["text"]))}
            if not refs:
                raise ValueError(f"No educational source evidence supports the requested topic: {requested}")
            catalog[requested] = sorted(refs)
    topics = config.topics or list(catalog)
    if not topics:
        # Neural retrieval can support paraphrases without lexical topic overlap.
        if settings.use_neural_retrieval:
            catalog = assessment_catalog(documents, " ".join(d["subject"] for d in documents))
            topics = list(catalog)
    if not topics:
        return {"assessment_plan": [], "final_response": {"status":"insufficient_knowledge", "answer":"No supported topics match the requested subject."}}
    if len(topics) > config.question_count and config.topics:
        raise ValueError("Question count must cover all selected topics")
    if settings.offline_mode:
        if config.question_count > len(topics) * len(set(config.question_types)):
            return {"assessment_plan": [], "final_response": {"status":"insufficient_knowledge", "answer":"The available source facts do not support this many distinct offline questions. Select fewer questions or add learning material."}}
        weights = [{"mcq": 1, "short_answer": 2, "long_answer": 4}[config.question_types[i % len(config.question_types)]] for i in range(config.question_count)]
        marks = [1] * config.question_count
        for _ in range(config.total_marks-config.question_count):
            idx = min(range(config.question_count), key=lambda j: marks[j] / weights[j])
            marks[idx] += 1
        slots = []
        for i in range(config.question_count):
            fraction = i / config.question_count
            difficulty = config.difficulty if config.difficulty != "balanced" else ("easy" if fraction < .3 else "medium" if fraction < .8 else "hard")
            topic_index = (i // len(config.question_types) + i % len(config.question_types)) % len(topics)
            slots.append(Slot(question_id=uid("q"), type=config.question_types[i % len(config.question_types)], marks=marks[i], topic=topics[topic_index], difficulty=difficulty, bloom_level={"easy": "remember", "medium": "understand", "hard": "analyze"}[difficulty]))
    else:
        plan = structured("planner", Plan, {"requirements": config.model_dump(), "topics": topics, "request": state["user_query"]}, tier="advanced", validator=lambda plan: validate_plan(plan.slots, config, set(topics)))
        slots=plan.slots
        planning_steps=[]
        for action in plan.evidence_requests[:8]:
            query=action.get("query","")
            topic=action.get("topic","")
            if not query or topic not in topics:
                raise ValueError("Planner evidence actions must target an available topic")
            found=retrieve(query,state["knowledge_base_id"],state["owner"])
            refs={r for chunk in found for r in chunk["source_refs"]}
            valid={r for group in catalog.values() for r in group}
            refs &= valid
            if refs:
                catalog[topic]=sorted(set(catalog[topic])|refs)
            planning_steps.append({"topic":topic,"query":query,"source_refs":sorted(refs)})
    validate_plan(slots, config, set(topics))
    return {"assessment_plan": [s.model_dump() for s in slots], "topic_evidence":catalog,"planning_steps":planning_steps if not settings.offline_mode else [], "config": config.model_dump(), "generated_questions": [], "evaluation_results": {"failed_question_ids": [s.question_id for s in slots]}}


def generate_question(slot, state):
    refs = state.get("topic_evidence", {}).get(slot.topic)
    evidence = evidence_for_sources(refs, state["knowledge_base_id"], state["owner"]) if refs else retrieve(slot.topic, state["knowledge_base_id"], state["owner"])
    if not evidence:
        raise ValueError(f"No evidence supports topic: {slot.topic}")
    for item in evidence:
        scan(item["text"])
    if settings.offline_mode:
        supported = extractive_answer(slot.topic, evidence)
        if not supported.supported:
            raise ValueError(f"No educational answer passage supports topic: {slot.topic}")
        excerpt = re.sub(r"\s*\[src_[^\]\s]+\]", "", supported.answer).strip()
        refs = supported.source_refs
        if slot.type == "mcq":
            # A transparent source-comprehension exercise, not synthetic factual distractors.
            options = [excerpt, "The source provides no information about this topic.", "The source states that the topic is unrelated to the course.", "The source explicitly rejects every statement about this topic."]
            question = Question(**slot.model_dump(), question=f"Which statement appears in the source material about {slot.topic}?", options=options, correct_answer_index=0, answer=excerpt, explanation="The selected statement is an exact excerpt of the cited source.", source_refs=refs)
        else:
            if slot.type == "short_answer":
                prompt = f"Briefly explain the main idea of {slot.topic}, using the source material."
            elif slot.difficulty == "hard":
                prompt = f"Analyze the key claims about {slot.topic} and justify them using the source material."
            else:
                prompt = f"Explain {slot.topic} in detail and support your answer with evidence from the source material."
            question = Question(**slot.model_dump(), question=prompt, answer=excerpt, explanation="Use the cited source excerpt as the marking reference.", source_refs=refs)
    else:
        evaluation=state.get("evaluation_results",{})
        question = structured("generator", Question, {"slot": slot.model_dump(), "sources":list(evidence_context(evidence).values()), "request": state["user_query"], "feedback":evaluation.get("question_feedback",{}).get(slot.question_id,evaluation.get("feedback",""))})
    if any(getattr(question, k) != v for k, v in slot.model_dump().items()):
        raise ValueError("Generated question differs from blueprint")
    allowed = {ref for item in evidence for ref in item["source_refs"]}
    if not set(question.source_refs) <= allowed:
        raise ValueError("Question invented source references")
    scan(question.model_dump_json())
    return {**question.model_dump(), "evidence": evidence}


def generate_node(state):
    failed = set(state["evaluation_results"].get("failed_question_ids", []))
    previous = {q["question_id"]: q for q in state.get("generated_questions", [])}
    slots = [Slot.model_validate(s) for s in state["assessment_plan"] if s["question_id"] in failed]
    def worker(slot):
        try:
            return slot.question_id, generate_question(slot, state)
        except ValueError as error:
            return slot.question_id, {**slot.model_dump(), "generation_error": str(error)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(copy_context().run, worker, slot) for slot in slots]
        for future in futures:
            qid, question = future.result()
            previous[qid] = question
    return {"generated_questions": [previous[s["question_id"]] for s in state["assessment_plan"]]}


def evaluate_node(state):
    questions = state["generated_questions"]
    failed, errors, seen, duplicates = set(), [], {}, set()
    for question in questions:
        qid = question["question_id"]
        if question.get("generation_error"):
            failed.add(qid)
            errors.append(question["generation_error"])
            continue
        normalized = " ".join(tokens(question["question"]))
        if normalized in seen:
            failed.add(qid)
            duplicates.add(qid)
            errors.append("Duplicate question; vary the concept or task")
        seen[normalized] = qid
        try:
            Question.model_validate(question)
        except ValueError as error:
            failed.add(qid)
            errors.append(str(error))
    if settings.use_neural_retrieval and not failed and len(questions) > 1:
        import numpy as np
        from .retrieval import vectors
        encoded = np.asarray(vectors([q["question"] for q in questions]))
        similarities = encoded @ encoded.T
        for i in range(len(questions)):
            for j in range(i):
                if similarities[i, j] >= .97:
                    failed.add(questions[i]["question_id"])
                    duplicates.add(questions[i]["question_id"])
                    errors.append("Semantically duplicate question; use a different learning objective")
    quality=[]
    individual_feedback={}
    if not settings.offline_mode and not failed:
        for start in range(0,len(questions),5):
            batch=questions[start:start+5]
            ids={q["question_id"] for q in batch}
            def validate_quality(verdict):
                if {q.question_id for q in verdict.questions}!=ids or len(verdict.questions)!=len(ids) or not set(verdict.duplicate_question_ids)<=ids:
                    raise ValueError("Evaluator must assess every batch question exactly once")
            evidence=[]
            for q in batch:
                evidence.extend(q["evidence"] or evidence_for_sources(q["source_refs"],state["knowledge_base_id"],state["owner"]))
            verdict=structured("evaluator",AssessmentQuality,{"questions":[{k:v for k,v in q.items() if k!="evidence"} for q in batch],"sources":list(evidence_context(evidence).values()),"requirements":state["config"]},tier="advanced",validator=validate_quality)
            for score in verdict.questions:
                quality.append(score.model_dump())
                if min(score.factual_correctness,score.answer_correctness,score.difficulty_alignment,score.clarity)<.8:
                    failed.add(score.question_id)
                    individual_feedback[score.question_id]=score.feedback
                    errors.append(score.feedback)
            failed.update(verdict.duplicate_question_ids)
            duplicates.update(verdict.duplicate_question_ids)
    review=settings.offline_mode or any(source.get("kind") in {"figure","ocr","image"} for q in questions for e in q.get("evidence",[]) for source in e["sources"])
    return {"evaluation_results": {"passed": not failed, "failed_question_ids": sorted(failed),"question_feedback":individual_feedback,"rubric":quality, "feedback": "; ".join(errors), "duplicate_count": len(duplicates), "marks_valid": sum(q["marks"] for q in questions) == state["config"]["total_marks"], "question_count_valid":len(questions)==state["config"]["question_count"], "topic_coverage_valid":set(state["config"]["topics"]) <= {q["topic"] for q in questions}, "requires_review": review}, "retry_count": state["retry_count"] + 1}


def after_evaluation(state):
    if state["evaluation_results"]["passed"]:
        return "assemble"
    return "generate" if state["retry_count"] < 3 else "failure"


def assemble(state):
    assessment_id = state.get("assessment_id") or uid("assessment")
    refs = {r for q in state["generated_questions"] for r in q["source_refs"]}
    evidence = [e for q in state["generated_questions"] for e in q["evidence"]]
    # Rehydrate references for unchanged revision questions, including older papers.
    for doc in store.listing("document", state["owner"], state["knowledge_base_id"]):
        matching = [s for s in doc["sources"] if s["source_id"] in refs]
        if matching:
            evidence.append({"filename": doc["metadata"]["filename"], "document_id": doc["document_id"], "sources": matching})
    if not refs <= {s["source_id"] for e in evidence for s in e["sources"]}:
        raise ValueError("Assessment cites deleted or unavailable sources")
    assessment = {"assessment_id": assessment_id, "parent_assessment_id":state.get("parent_assessment_id"), "knowledge_base_id": state["knowledge_base_id"], "title": state["config"]["subject"] + " Assessment", "config": state["config"], "total_marks": state["config"]["total_marks"], "duration_minutes": state["config"]["duration_minutes"], "questions": [{k: v for k, v in q.items() if k != "evidence"} for q in state["generated_questions"]], "sources": source_cards(evidence, refs), "evaluation": state["evaluation_results"], "mode": "offline_source_exercises" if settings.offline_mode else "llm"}
    store.put(assessment_id, "assessment", state["owner"], state["knowledge_base_id"], assessment)
    return {"final_response": {"status": "assessment_created", "assessment": assessment}}


def failure(state):
    return {"final_response": {"status": "validation_failed", "answer": "Assessment could not pass validation within two correction attempts. Add more source material or reduce the question count.", "evaluation": state["evaluation_results"]}}


def build_graph(checkpointer=None):
    graph = StateGraph(WorkflowState)
    for name, fn in [("guard", guard), ("classify", intent_node), ("clarify", clarify), ("template", template), ("answer", answer_node), ("plan", plan_node), ("revise_plan",revision_plan), ("generate", generate_node), ("evaluate", evaluate_node), ("assemble", assemble), ("failure", failure)]:
        graph.add_node(name, measured(name, fn))
    graph.add_edge(START, "guard")
    graph.add_edge("guard", "classify")
    graph.add_conditional_edges("classify", route, {k: k for k in ["clarify", "template", "answer", "plan", "revise_plan"]})
    graph.add_edge("revise_plan", "generate")
    graph.add_conditional_edges("plan", lambda s: "generate" if s["assessment_plan"] else END, {"generate": "generate", END: END})
    graph.add_edge("generate", "evaluate")
    graph.add_conditional_edges("evaluate", after_evaluation, {k: k for k in ["assemble", "generate", "failure"]})
    for name in ["clarify", "template", "answer", "assemble", "failure"]:
        graph.add_edge(name, END)
    return graph.compile(checkpointer=checkpointer)


graph = build_graph()


def execute(kb, owner, query, config=None, revision_state=None, assessment_id=None,request_id=None,resume=False):
    scan(query)
    require_intelligence()
    request_id, start = request_id or uid("request"), time.perf_counter()
    previous_trace=store.get(request_id,owner,"trace") if resume else None
    token = calls.set(list(previous_trace.get("calls",[])) if previous_trace else [])
    timing_token = node_timings.set(list(previous_trace.get("nodes",[])) if previous_trace else [])
    status = "error"
    state = {}
    span_context=observation("cognify-workflow")
    span=span_context.__enter__()
    try:
        initial = {"request_id": request_id, "knowledge_base_id": kb, "owner": owner, "user_query": query, "retry_count": 0}
        if config:
            initial["config"] = config
        if assessment_id:
            initial["target_assessment_id"] = assessment_id
        if revision_state:
            scan(query)
            state = {**initial, **revision_state}
            for _ in range(3):
                state.update(measured("generate", generate_node)(state))
                state.update(measured("evaluate", evaluate_node)(state))
                if state["evaluation_results"]["passed"]:
                    break
            state.update(assemble(state) if state["evaluation_results"]["passed"] else failure(state))
        else:
            if settings.checkpointing_enabled:
                from .persistence import checkpointer,run_config
                persistent=build_graph(checkpointer())
                if resume:
                    saved=persistent.get_state(run_config(owner,request_id))
                    if not saved.values:
                        raise ValueError("No checkpoint exists for this request")
                    if not saved.next and saved.values.get("final_response",{}).get("status")=="validation_failed":
                        persistent.update_state(run_config(owner,request_id),{"retry_count":0},as_node="evaluate")
                state=persistent.invoke(None if resume else initial,run_config(owner,request_id))
            else:
                state = graph.invoke(initial, {"recursion_limit": 40})
        status = state["final_response"]["status"]
        return {**state["final_response"], "request_id": request_id, "mode": "offline" if settings.offline_mode else "llm"}
    finally:
        telemetry = calls.get() or []
        trace = {"request_id": request_id, "status": status, "intent": state.get("intent"), "mode": "offline" if settings.offline_mode else "llm", "latency_ms": round((time.perf_counter()-start)*1000), "nodes": node_timings.get() or [], "calls": telemetry, "retry_count": max(0, state.get("retry_count", 0)-1), "retrieved_count": len(state.get("retrieved_chunks", [])), "input_tokens": sum(c["input_tokens"] for c in telemetry), "output_tokens": sum(c["output_tokens"] for c in telemetry), "cost_usd": sum(c["cost_usd"] or 0 for c in telemetry), "cost_complete": all(c["cost_usd"] is not None for c in telemetry)}
        trace["retry_count"]=(previous_trace.get("retry_count",0) if previous_trace else 0)+state.get("qa_retry_count",max(0,state.get("retry_count",0)-1))
        trace["latency_ms"]+=(previous_trace.get("latency_ms",0) if previous_trace else 0)
        trace["grounding"]=state.get("grounding",{})
        trace["evaluation"]=state.get("evaluation_results",{})
        trace["planning_steps"]=state.get("planning_steps",[])
        trace["cost_basis"]="provider_token_price_estimate"
        if span:
            trace["external_trace_id"]=span.trace_id
            span.update(metadata={k:v for k,v in trace.items() if k not in {"grounding","evaluation","planning_steps"}})
        span_context.__exit__(None,None,None)
        store.put(request_id, "trace", owner, kb, trace)
        calls.reset(token)
        node_timings.reset(timing_token)

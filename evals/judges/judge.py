"""LLM-as-judge for generation quality. One structured call per answer (free-tier budget), returning:

- claims          the answer split into atomic claims, each marked supported/unsupported by the retrieved
                  context → faithfulness = supported / total
- correctness     1–5 agreement with the reference answer (omitted for unanswerable items)
- relevance       1–5: does the answer address the question?
- citation_checks for each [n]: does the quoted text actually support the claim it is attached to?
                  (the system already verified the quote *exists*; this checks it is *relevant*)

The judge is a different model family from the generator (Qwen vs gpt-oss) to reduce self-preference bias,
and is calibrated against human labels (judges/calibrate.py) before its scores are trusted.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from evals import cache
from lexrag.query.llm_call import is_infra_error

JUDGE_VERSION = "j1"   # bump when the prompt or schema changes: invalidates cached verdicts

JUDGE_PROMPT = """You are a strict evaluator of answers about Indian law.

<question>
{question}
</question>

<reference_answer>
{reference}
</reference_answer>

<retrieved_context>
{context}
</retrieved_context>

<answer_under_test>
{answer}
</answer_under_test>

<citations>
{citations}
</citations>

Evaluate the answer under test:
1. claims: split it into short atomic factual claims (ignore filler like "Yes,"). For each, supported=true only
   if the retrieved context states it or it follows directly; outside knowledge does not count, even if true.
2. correctness (1-5) against the reference answer: 5 = same substance, nothing important missing or wrong;
   4 = minor omission; 3 = partly correct or important omission; 2 = mostly wrong or missing; 1 = wrong.
   If there is no reference answer, give 3.
3. relevance (1-5): 5 = directly answers the question asked; 1 = does not address it.
4. citation_checks: for each citation marker n, supports_claim=true if the quote supports the sentence it is
   attached to in the answer. Return an empty list if there are no citations.
5. rationale: one or two sentences on the main problem, or "ok"."""


class ClaimVerdict(BaseModel):
    claim: str
    supported: bool


class CitationCheck(BaseModel):
    marker: int
    supports_claim: bool


class JudgeVerdict(BaseModel):
    claims: list[ClaimVerdict]
    correctness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    citation_checks: list[CitationCheck] = Field(default_factory=list)
    rationale: str = ""


class Judge:
    def __init__(self, model: str, provider: str | None = None, llm=None):
        self.model = model
        self._llm = llm
        self.provider = provider
        self.calls = 0

    @property
    def llm(self):
        if self._llm is None:
            from lexrag.utils.model_loader import ModelLoader

            # verdicts are ~100–300 tokens; Groq free tier caps Qwen at 1000 output tokens/minute
            # max_retries: ride out free-tier per-minute limits (SDK honours retry-after)
            self._llm = ModelLoader().load_llm(self.provider, self.model, temperature=0, max_tokens=900,
                                               max_retries=10)
        return self._llm

    def judge(self, question: str, reference: str | None, context: list[str], answer: str,
              citations: list[dict]) -> dict:
        ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(context, 1)) or "(none)"
        cits = "\n".join(f"[{c['marker']}] {c['reference']}: \"{c['quote']}\"" for c in citations) or "(none)"
        key = cache.make_key("judge", JUDGE_VERSION, self.model, question, reference, ctx, answer, cits)
        if (hit := cache.get(key)) is not None:
            return hit
        prompt = JUDGE_PROMPT.format(question=question, reference=reference or "(none)", context=ctx,
                                     answer=answer, citations=cits)
        verdict = None
        last = None
        for method in ("json_schema", "function_calling"):
            try:
                verdict = self.llm.with_structured_output(JudgeVerdict, method=method).invoke(prompt)
                self.calls += 1
                if verdict is not None:
                    break
            except Exception as e:  # provider validation errors; try the other decoding path
                if is_infra_error(e):   # outage / out of credit: the other method would only hide the cause
                    raise
                last = e
        if verdict is None:
            raise RuntimeError(f"judge failed: {last}")
        result = verdict.model_dump()
        cache.put(key, "judge", result)
        return result


def scores_from_verdict(v: dict, has_reference: bool) -> dict[str, float]:
    claims = v.get("claims") or []
    checks = v.get("citation_checks") or []
    out = {"relevance": (v["relevance"] - 1) / 4}
    if claims:
        out["faithfulness"] = sum(c["supported"] for c in claims) / len(claims)
    if has_reference:
        out["correctness"] = (v["correctness"] - 1) / 4
    if checks:
        out["citation_support"] = sum(c["supports_claim"] for c in checks) / len(checks)
    return out

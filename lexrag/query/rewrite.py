"""History-aware question rewriting (v0 behaviour): turn a follow-up like "and what about its
exceptions?" into a standalone question before retrieval. No-op without chat history."""
from __future__ import annotations

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field

from lexrag.prompts.prompt_library import PROMPT_REGISTRY
from lexrag.query.llm_call import CallStats, structured


class PersonalQuestion(BaseModel):
    needed: list[int] = Field(description="Numbers of the details that change which legal rule answers the question; usually empty")
    question: str = Field(description="The standalone question, including only the needed details")


def rewrite_question(llm, question: str, chat_history: list[BaseMessage] | None) -> str:
    if not chat_history:
        return question
    chain = PROMPT_REGISTRY["contextualize_question"] | llm | StrOutputParser()
    rewritten = chain.invoke({"input": question, "chat_history": chat_history}).strip()
    return rewritten or question


def rewrite_personal(llm, question: str, chat_history: list[BaseMessage] | None, facts: list[str],
                     stats: CallStats) -> tuple[str, list[str]]:
    """With saved details about the person asking (lexrag/memory.py), so "can I get bail?" searches for the offence
    they mentioned. Returns the question and the details that matter to it. The model has to name those first: when it
    names none, the question goes on exactly as it would without memory."""
    stats.private = True
    out = structured(llm, "contextualize_personal", PersonalQuestion, {
        "input": question, "chat_history": chat_history or [],
        "facts": "\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1))}, stats)
    used = [facts[i - 1] for i in dict.fromkeys(out.needed) if 0 < i <= len(facts)] if out else []
    if not used:
        return rewrite_question(llm, question, chat_history), []
    return out.question.strip() or question, used

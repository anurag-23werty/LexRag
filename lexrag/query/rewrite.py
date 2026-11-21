"""History-aware question rewriting (v0 behaviour): turn a follow-up like "and what about its
exceptions?" into a standalone question before retrieval. No-op without chat history."""
from __future__ import annotations

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser

from lexrag.prompts.prompt_library import PROMPT_REGISTRY


def rewrite_question(llm, question: str, chat_history: list[BaseMessage] | None) -> str:
    if not chat_history:
        return question
    chain = PROMPT_REGISTRY["contextualize_question"] | llm | StrOutputParser()
    rewritten = chain.invoke({"input": question, "chat_history": chat_history}).strip()
    return rewritten or question

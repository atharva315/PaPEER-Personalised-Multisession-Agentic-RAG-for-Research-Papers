
from typing import Generator

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient

from backend.config import (
    GOOGLE_API_KEY,
    GEMINI_CHAT_MODEL,
    GEMINI_MAX_RETRIES,
    GEMINI_TIMEOUT,
    TAVILY_API_KEY,
)

from backend.models import BtwRouteDecision
from backend.llm_utils import content_to_text


llm = ChatGoogleGenerativeAI(
    model=GEMINI_CHAT_MODEL,
    api_key=GOOGLE_API_KEY,
    max_retries=GEMINI_MAX_RETRIES,
    timeout=GEMINI_TIMEOUT,
    thinking_level="low",
)


def handle_btw(query: str) -> Generator[str, None, None]:
    """Off-topic side channel; does not touch vector store or checkpointer."""

    route_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Decide if answering this question requires a real-time web search "
            "(recent events, current prices, breaking news) or if your general "
            "knowledge is sufficient.",
        ),
        ("human", "{query}"),
    ])

    decision = (
        route_prompt
        | llm.with_structured_output(
            BtwRouteDecision,
            method="json_schema",
        )
    ).invoke({"query": query})

    if decision.needs_web_search:
        client = TavilyClient(api_key=TAVILY_API_KEY)
        results = client.search(query, max_results=3)

        search_results = results.get("results", [])

        if search_results:
            context = "\n\n".join(
                r.get("content", "") for r in search_results
            )
            sources = "\n".join(
                f"- {r.get('url', '')}" for r in search_results
            )
        else:
            context = "No web search results were found."
            sources = ""

        answer_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Answer the question using the web search results below. "
                "Be concise and do not invent unsupported facts.\n\n"
                f"Results:\n{context}\n\nSources:\n{sources}",
            ),
            ("human", "{query}"),
        ])

    else:
        answer_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Answer the question concisely from your general knowledge.",
            ),
            ("human", "{query}"),
        ])

    for chunk in (answer_prompt | llm).stream({"query": query}):
        text = content_to_text(chunk.content)

        if text:
            yield text

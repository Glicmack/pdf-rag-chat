"""Build prompts and call Claude for question answering."""
import anthropic


SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided document excerpts.

Rules:
- Answer ONLY based on the provided context. Do not use outside knowledge.
- Cite your sources using the format: (filename, Page N)
- Include relevant direct quotes from the context to support your answer.
- If the context does not contain enough information, say: "I don't have enough information in the provided documents to answer this question."
- Be concise and accurate."""


def build_prompt(question: str, chunks: list[dict]) -> tuple[str, str]:
    """Build system and user prompts for Claude."""
    if not chunks:
        user_msg = f"Question: {question}\n\nNo relevant context was found in the uploaded documents."
        return SYSTEM_PROMPT, user_msg

    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[Source {i}] {chunk['filename']}, Page {chunk['page_num']}:\n{chunk['text']}"
        )
    context_block = "\n\n".join(context_parts)
    user_msg = f"Context:\n{context_block}\n\nQuestion: {question}"
    return SYSTEM_PROMPT, user_msg


def ask(
    question: str,
    chunks: list[dict],
    api_key: str,
    model: str = "claude-haiku-4-5-20251001",
) -> str:
    """Send a question with context to Claude and return the response."""
    system, user_msg = build_prompt(question, chunks)
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user_msg}],
    )
    return response.content[0].text

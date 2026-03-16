import os
from typing import Any

from openai import AsyncOpenAI


async def openai_complete_with_logprob(
    model: str,
    prompt: str,
    *,
    system_prompt: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
    top_logprobs: int = 5,
    max_tokens: int = 1,
) -> dict[str, Any]:
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    client = AsyncOpenAI() if base_url is None else AsyncOpenAI(base_url=base_url)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    resp = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        logprobs=True,
        top_logprobs=top_logprobs,
    )

    choice = resp.choices[0]
    content = (choice.message.content or "").strip()

    token_logprobs: dict[str, float] = {}
    logprob_obj = getattr(choice, "logprobs", None)
    if logprob_obj and getattr(logprob_obj, "content", None):
        first = logprob_obj.content[0]
        token = getattr(first, "token", None)
        lp = getattr(first, "logprob", None)
        if token is not None and lp is not None:
            token_logprobs[token.strip()] = float(lp)

        for t in getattr(first, "top_logprobs", []) or []:
            tk = getattr(t, "token", None)
            tlp = getattr(t, "logprob", None)
            if tk is not None and tlp is not None:
                token_logprobs[tk.strip()] = float(tlp)

    return {
        "content": content,
        "token_logprobs": token_logprobs,
        "raw": resp,
    }

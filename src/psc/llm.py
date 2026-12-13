"""Coach model behind any OpenAI-compatible endpoint (vLLM, llama.cpp, `transformers serve`)."""

import json
import os
import re
import urllib.request
from collections.abc import Callable


def chat_model(
    url: str, model: str, key: str | None = None, timeout: float = 20
) -> Callable[[str, str], str]:
    """Return the (system, user) -> reply function that `coach` expects."""

    def ask(system: str, user: str) -> str:
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.3,
            "max_tokens": 200,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            f"{url.rstrip('/')}/chat/completions", json.dumps(body).encode(), headers
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            reply = json.load(response)["choices"][0]["message"]["content"] or ""
        return re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()

    return ask


def from_environment() -> Callable[[str, str], str] | None:
    """PSC_LLM_URL and PSC_LLM_MODEL turn the model on; without them the Coach uses templates."""
    url, model = os.environ.get("PSC_LLM_URL"), os.environ.get("PSC_LLM_MODEL")
    return chat_model(url, model, os.environ.get("PSC_LLM_KEY")) if url and model else None

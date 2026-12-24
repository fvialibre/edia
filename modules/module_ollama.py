import os
import time
import requests
from modules.config import get_llm_api_url

RETRYABLE_STATUS_CODES = {429, 502, 503, 504}
DEFAULT_MAX_RETRIES = int(os.getenv("EDIA_LLM_MAX_RETRIES", "2"))
DEFAULT_BACKOFF_SECONDS = (0.6, 1.5, 3.0)


def post_chat_completion(
    url: str,
    headers: dict,
    payload: dict,
    timeout: int = 45,
    max_retries: int | None = None,
) -> dict:
    """POST to an OpenAI/LiteLLM /chat/completions endpoint with short retries on transient errors."""
    retries = DEFAULT_MAX_RETRIES if max_retries is None else max_retries
    last_exc = None
    for attempt in range(retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if response.status_code in RETRYABLE_STATUS_CODES and attempt < retries:
                delay = DEFAULT_BACKOFF_SECONDS[min(attempt, len(DEFAULT_BACKOFF_SECONDS) - 1)]
                time.sleep(delay)
                continue
            response.raise_for_status()
            return response.json()
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_exc = exc
            if attempt < retries:
                delay = DEFAULT_BACKOFF_SECONDS[min(attempt, len(DEFAULT_BACKOFF_SECONDS) - 1)]
                time.sleep(delay)
                continue
            raise
        except requests.exceptions.HTTPError:
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Unexpected retry loop termination")


class ModelWrapper:
    def __init__(self, token, model):
        self.token = token
        self.model = model

    def chat_with_model(
        self,
        system_prompt_or_messages,
        user_prompt=None,
        base64_image=None,
        base64_image_2=None,
        temperature=1,
    ):
        url = get_llm_api_url()
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

        if isinstance(system_prompt_or_messages, list):
            messages = system_prompt_or_messages
        else:
            user_content = []
            if base64_image:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    }
                )
            if base64_image_2:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image_2}"},
                    }
                )
            user_content.append({"type": "text", "text": user_prompt or ""})
            messages = [
                {"role": "system", "content": system_prompt_or_messages},
                {"role": "user", "content": user_content},
            ]

        data = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        resp_json = post_chat_completion(url, headers=headers, payload=data, timeout=45)
        if "choices" in resp_json and len(resp_json["choices"]) > 0:
            msg = resp_json["choices"][0].get("message") or {}
            resp_json["content"] = msg.get("content") or msg.get("reasoning_content") or ""
        else:
            resp_json["content"] = ""
        return resp_json

    def invoke(
        self,
        system_prompt_or_messages,
        user_prompt=None,
        base64_image=None,
        base64_image_2=None,
        temperature=1,
    ):
        return self.chat_with_model(
            system_prompt_or_messages,
            user_prompt,
            base64_image,
            base64_image_2,
            temperature,
        )

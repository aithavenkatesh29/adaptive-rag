import time, random
from openai import OpenAI, RateLimitError, APIConnectionError, APITimeoutError
import config

client = OpenAI(api_key=config.API_KEY)


def chat(messages, json_mode=False, temperature=0.0, max_tokens=300):
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    for attempt in range(6):
        t0 = time.perf_counter()          # latency of the successful attempt only
        try:
            r = client.chat.completions.create(
                model=config.LLM_MODEL, messages=messages,
                temperature=temperature, max_tokens=max_tokens, **kwargs,
            )
            break
        except RateLimitError as e:
            if getattr(e, "code", None) == "insufficient_quota" or attempt == 5:
                raise                      # out of credits: stop, don't retry
            time.sleep(2 ** attempt + random.random())
        except (APIConnectionError, APITimeoutError):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt + random.random())
    return {
        "text": r.choices[0].message.content,
        "prompt_tokens": r.usage.prompt_tokens,
        "completion_tokens": r.usage.completion_tokens,
        "latency": time.perf_counter() - t0,
    }
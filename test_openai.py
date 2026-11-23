from openai import OpenAI
import config

client = OpenAI(api_key=config.API_KEY)
r = client.chat.completions.create(
    model=config.LLM_MODEL,
    messages=[{"role": "user", "content": "Say hello in 5 words."}],
)
print(r.choices[0].message.content)
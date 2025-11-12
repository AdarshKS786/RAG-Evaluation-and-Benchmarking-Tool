import os
import time
from typing import List, Dict, Any

try:
    import openai
except Exception:
    openai = None

from transformers import pipeline


class Reader:
    def __init__(self, backend: str = 'openai', hf_model: str = 'gpt2'):
        self.backend = backend
        self.hf_model = hf_model
        if backend == 'hf':
            self.nlp = pipeline('text-generation', model=hf_model, device=-1)
        if backend == 'openai' and openai:
            openai.api_key = os.getenv('OPENAI_API_KEY')

    def generate_answer(self, query: str, contexts: List[Dict[str, Any]], max_tokens: int = 150) -> Dict:
        prompt = self._build_prompt(query, contexts)
        t0 = time.time()
        if self.backend == 'openai' and openai and os.getenv('OPENAI_API_KEY'):
            resp = openai.ChatCompletion.create(
                model='gpt-4o',
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens
            )
            out = resp['choices'][0]['message']['content']
            token_usage = resp.get('usage', {})
            latency = int((time.time() - t0) * 1000)
            return {'answer': out, 'usage': token_usage, 'latency_ms': latency, 'raw': resp}
        else:
            # local HF fallback: simple generation
            gen = self.nlp(prompt, max_length= max_tokens + len(prompt.split()), do_sample=False)
            out = gen[0]['generated_text']
            return {'answer': out, 'usage': {}, 'latency_ms': int((time.time()-t0)*1000), 'raw': gen}

    def _build_prompt(self, query, contexts):
        s = "CONTEXT:\n"
        for c in contexts:
            s += f"- {c.get('text','')}\n"
        s += "\nQUESTION: " + query + "\nAnswer concisely and cite sources with their chunk ids."
        return s
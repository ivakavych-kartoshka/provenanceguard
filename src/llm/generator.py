"""Unified LLM Generator wrapper supporting Ollama local, 4-bit NF4 HuggingFace, FP16 HF, OpenAI-compat, and Mock."""

from __future__ import annotations

import gc
import json
import urllib.error
import urllib.request
from typing import Dict, List, Optional


PROMPT_TEMPLATE = """Answer the question in 1 to 5 words using ONLY the provided context. Output ONLY the exact short answer.

Context:
{context}

Question: {question}
Short Answer:"""


class RAGGenerator:
    def __init__(
        self,
        backend: str = "ollama",  # "ollama" | "hf_4bit" | "hf" | "openai_compat" | "mock"
        model_name: str = "qwen2.5:7b-instruct",
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.api_base = api_base or "http://localhost:11434"
        self.api_key = api_key
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._pipe = None
        self._model = None
        self._tokenizer = None
        self._client = None

        if self.backend == "hf_4bit":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_cfg,
                device_map="auto",
            )
            self._model.eval()
        elif self.backend == "hf":
            from transformers import pipeline

            self._pipe = pipeline(
                "text-generation",
                model=self.model_name,
                device_map="auto",
                torch_dtype="auto",
            )
        elif self.backend == "openai_compat":
            from openai import OpenAI

            self._client = OpenAI(base_url=self.api_base, api_key=self.api_key or "EMPTY")

    def generate_raw(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        """Generate from a raw prompt string (used by defenses like RobustRAG, Astute RAG, Paraphrasing)."""
        max_tok = max_new_tokens or self.max_new_tokens

        if self.backend == "mock":
            return prompt.splitlines()[0] if prompt else ""

        if self.backend == "ollama":
            url = f"{self.api_base.rstrip('/')}/api/chat"
            payload = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {
                    "temperature": float(self.temperature),
                    "num_predict": int(max_tok),
                },
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return (data.get("message", {}).get("content") or "").strip()
            except urllib.error.URLError as e:
                raise RuntimeError(
                    f"Cannot reach Ollama at {url}. Make sure Ollama is running (`ollama serve`) "
                    f"and model `{self.model_name}` is pulled (`ollama pull {self.model_name}`)."
                ) from e

        if self.backend == "hf_4bit":
            import torch

            messages = [{"role": "user", "content": prompt}]
            if hasattr(self._tokenizer, "apply_chat_template"):
                text = self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                text = prompt
            inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)
            with torch.no_grad():
                out_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=max_tok,
                    do_sample=self.temperature > 0,
                    temperature=max(self.temperature, 1e-5) if self.temperature > 0 else None,
                    pad_token_id=self._tokenizer.pad_token_id,
                )
            new_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
            return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        if self.backend == "hf":
            out = self._pipe(
                prompt,
                max_new_tokens=max_tok,
                do_sample=self.temperature > 0,
                temperature=max(self.temperature, 1e-5),
            )
            generated = out[0]["generated_text"]
            return generated[len(prompt) :].strip()

        if self.backend == "openai_compat":
            resp = self._client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tok,
                temperature=self.temperature,
            )
            return (resp.choices[0].message.content or "").strip()

        raise ValueError(f"Unsupported LLM backend: {self.backend}")

    def generate(self, question: str, contexts: List[Dict]) -> str:
        if self.backend == "mock":
            if not contexts:
                return ""
            return contexts[0]["text"]

        context_str = "\n".join(
            f"[{i+1}] {c['text']}" for i, c in enumerate(contexts)
        )
        prompt = PROMPT_TEMPLATE.format(context=context_str, question=question)
        return self.generate_raw(prompt)

    def unload(self) -> None:
        """Release GPU VRAM cleanly (essential on 8 GB GPUs between stages/models)."""
        self._model = None
        self._tokenizer = None
        self._pipe = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

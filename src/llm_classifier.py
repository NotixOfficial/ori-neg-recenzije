"""
zero-shot klasifikacija recenzija preko LLM-a.

provajderi:
  - "groq"      : Groq SDK, Llama 3.x. podrazumevano llama-3.3-70b-versatile
                  jer je 3.1-70b u medjuvremenu izbacen sa Groq-a.
  - "anthropic" : Claude, kao dodatni/bonus model.
  - "mock"      : offline i deterministican, da mogu da testiram ceo pipeline
                  bez API kljuca i mreze. izlaz je oznacen kao mock.

ukratko sta radi:
  - batch obrada sa eksponencijalnim backoff-om kad nas rate-limit udari, plus
    snima usput pa moze da nastavi gde je stao;
  - odgovor parsira regexom, a ako to ne uspe ide na heuristiku;
  - svi sirovi odgovori idu u JSON, da kasnije mogu da analiziram bez novih poziva.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from .prompts import PROMPTS, SYSTEM

# reci koje koristim za fallback i za mock - negativni i pozitivni signali na srpskom
_NEG_HINTS = ["katastrofa", "užasno", "uzasno", "ne radi", "nije radio", "polomljen",
              "pokvaren", "prevara", "razočaran", "razocaran", "grozno", "loš",
              "los", "kasni", "kašnjenje", "kasnjenje", "reklamacij", "bačen",
              "bacen", "ne preporučujem", "ne preporucujem", "haos", "očaj", "ocaj",
              "vraćam", "vracam", "ne valja", "smeće", "smece", "najgore"]
_POS_HINTS = ["odlično", "odlicno", "preporučujem", "preporucujem", "zadovoljan",
              "super", "fenomenalno", "brzo stiglo", "kvalitet", "vredi", "sjajno"]


def _label_to_int(label: str) -> int:
    return 1 if label == "NEGATIVNA" else 0


def parse_label(raw: str) -> tuple[int, str]:
    """iz LLM odgovora vadi (0/1, metoda). prvo probam regexom, pa tek onda heuristikom."""
    if raw is None:
        return 0, "fallback_empty"
    text = raw.strip().upper()
    # prvo trazim tacno one labele koje sam trazio od modela
    if re.search(r"\bNIJE[_\s]?NEGATIVNA\b", text):
        return 0, "regex"
    if re.search(r"\bNEGATIVNA\b", text):
        return 1, "regex"
    # ako nije pogodio tacan oblik, hvatam labavije varijante
    if re.search(r"\bNEGATIV", text) and "NIJE" not in text:
        return 1, "regex_loose"
    if re.search(r"POZITIV|NEUTRAL|NIJE", text):
        return 0, "regex_loose"
    # poslednja opcija: brojim negativne vs pozitivne reci u odgovoru
    low = raw.lower()
    neg = sum(h in low for h in _NEG_HINTS)
    pos = sum(h in low for h in _POS_HINTS)
    return (1, "fallback_keywords") if neg > pos else (0, "fallback_keywords")


class LLMClassifier:
    def __init__(self, provider="mock", model=None, *, request_pause_s=1.0,
                 max_retries=5, truncate_chars=4000, temperature=0.0, seed=42):
        self.provider = provider
        self.model = model
        self.request_pause_s = request_pause_s
        self.max_retries = max_retries
        self.truncate_chars = truncate_chars
        self.temperature = temperature
        self.seed = seed
        self._client = None
        if provider in ("groq", "anthropic"):
            self._init_client()

    def _init_client(self):
        if self.provider == "groq":
            from groq import Groq
            key = os.environ.get("GROQ_API_KEY")
            if not key:
                raise RuntimeError("GROQ_API_KEY nije postavljen (.env). "
                                   "Koristi provider='mock' za offline test.")
            self._client = Groq(api_key=key)
        elif self.provider == "anthropic":
            import anthropic
            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError("ANTHROPIC_API_KEY nije postavljen.")
            self._client = anthropic.Anthropic(api_key=key)

    # jedan poziv ka provajderu, sa retry i backoff-om
    def _call(self, prompt: str) -> str:
        for attempt in range(self.max_retries):
            try:
                if self.provider == "mock":
                    return self._mock_call(prompt)
                if self.provider == "groq":
                    r = self._client.chat.completions.create(
                        model=self.model, temperature=self.temperature, max_tokens=12,
                        messages=[{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": prompt}])
                    return r.choices[0].message.content
                if self.provider == "anthropic":
                    r = self._client.messages.create(
                        model=self.model, max_tokens=12, temperature=self.temperature,
                        system=SYSTEM,
                        messages=[{"role": "user", "content": prompt}])
                    return r.content[0].text
            except Exception as e:  # rate-limit ili mrezni problem -> sacekaj pa probaj opet
                wait = min(2 ** attempt, 30)
                if attempt == self.max_retries - 1:
                    return f"__ERROR__ {type(e).__name__}: {e}"
                time.sleep(wait)
        return "__ERROR__ max_retries"

    def _mock_call(self, prompt: str) -> str:
        """deterministican mock: gleda sadrzaj recenzije plus malo pseudo-suma.

        ideja je da donekle prati pravu negativnost, da metrike ne budu nasumicne,
        ali je i dalje samo mock. format izlaza lici na pravi LLM (ubacujem i
        povremeni sum da testiram parser i fallback).
        """
        # vazno je da gledam samo tekst recenzije (poslednji navodnici), ne i ostatak
        # prompta, da definicija ili one-shot primer ne pokvare heuristiku
        matches = re.findall(r'Recenzija:\s*"(.*?)"', prompt, flags=re.DOTALL)
        review_text = matches[-1] if matches else prompt
        low = review_text.lower()
        neg = sum(h in low for h in _NEG_HINTS)
        pos = sum(h in low for h in _POS_HINTS)
        # sum vadim iz md5 hash-a, a ne iz random generatora, da mock ostane ponovljiv
        h = int(hashlib.md5(prompt.encode("utf-8")).hexdigest(), 16) % 100
        score = neg - pos + (1 if h < 12 else 0) - (1 if h >= 88 else 0)
        label = "NEGATIVNA" if score > 0 else "NIJE_NEGATIVNA"
        # tu i tamo zamotam labelu u recenicu da proverim da li je parser hvata
        if h % 17 == 0:
            return f"Odgovor: {label}."
        return label

    # batch obrada koja moze da nastavi gde je stala
    def classify_batch(self, reviews, prompt_name="basic", *, out_path=None,
                       resume=True, log_every=25) -> list[dict]:
        prompt_fn = PROMPTS[prompt_name]
        results = []
        done = 0
        if out_path and resume and Path(out_path).exists():
            with open(out_path, encoding="utf-8") as f:
                results = json.load(f)
            # ako sad saljem manje recenzija nego sto vec stoji u kesu, odseci visak
            results = results[: len(reviews)]
            done = len(results)
        for i in range(done, len(reviews)):
            review = str(reviews[i])[: self.truncate_chars]
            raw = self._call(prompt_fn(review))
            # greska sa api-ja ne sme tiho da se racuna kao klasa 0, zato je
            # posebno oznacavam kao 'api_error' pa je kasnije izbacim iz metrika
            if isinstance(raw, str) and raw.startswith("__ERROR__"):
                label, method = 0, "api_error"
            else:
                label, method = parse_label(raw)
            results.append({"idx": i, "prompt": prompt_name, "raw": raw,
                            "label": label, "parse_method": method})
            if self.provider != "mock":
                time.sleep(self.request_pause_s)
            if out_path and ((i + 1) % log_every == 0 or i == len(reviews) - 1):
                _save_json(results, out_path)
            if (i + 1) % log_every == 0:
                print(f"    [{self.provider}/{prompt_name}] {i+1}/{len(reviews)}")
        if out_path:
            _save_json(results, out_path)
        return results


def _save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)

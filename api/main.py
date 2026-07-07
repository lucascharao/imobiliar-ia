"""Imobiliar[IA] — AI-powered property search API.

POST /search accepts either a text query or an audio file describing the
desired property. Audio is transcribed with Groq Whisper; the query is parsed
into structured filters by Claude; properties are filtered and ranked locally.
"""

import json
import logging
import os
import re
import unicodedata
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("imob-api")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

PROPERTIES = json.loads((Path(__file__).parent / "properties.json").read_text(encoding="utf-8"))

CITIES = ["Balneário Camboriú", "Itapema", "Porto Belo", "Bombinhas", "Itajaí"]

app = FastAPI(title="Imobiliar[IA] API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


EXTRACTION_PROMPT = """Você é o motor de busca de uma imobiliária no litoral de Santa Catarina.
Cidades atendidas: Balneário Camboriú, Itapema, Porto Belo, Bombinhas e Itajaí.
Tipos: casa, apartamento. Operações: venda, aluguel (locação anual).
Features conhecidas: frente mar, vista mar, perto da praia, piscina, piscina privativa,
varanda gourmet, churrasqueira, academia, mobiliado, pet friendly, condomínio fechado,
sacada, quintal, home office, área de lazer completa, rooftop, alto padrão, cobertura, 2 vagas, 3 vagas.

Extraia do pedido do cliente um JSON com os filtros. Responda APENAS o JSON, sem markdown:
{
  "cities": [],            // cidades citadas (nomes exatos da lista) ou [] se não citou
  "type": null,            // "casa" | "apartamento" | null
  "operation": null,       // "venda" | "aluguel" | null (comprar=venda, alugar/morar de aluguel=aluguel)
  "bedrooms_min": null,    // número mínimo de quartos/dormitórios/suítes citado
  "price_max": null,       // teto de preço em reais (ex: "até 2 milhões" -> 2000000, "até 5 mil por mês" -> 5000)
  "price_min": null,
  "features": [],          // features da lista conhecida que o cliente pediu
  "summary": ""            // 1 frase curta em PT-BR confirmando o que o cliente busca
}

Pedido do cliente: """


# frases que o Whisper alucina quando o áudio está em silêncio
WHISPER_HALLUCINATIONS = [
    "legenda", "legendas pela comunidade", "amara.org", "adriana zanotto",
    "obrigado por assistir", "não esqueça de se inscrever", "tchau, tchau",
]


async def transcribe_audio(data: bytes, filename: str) -> str:
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            files={"file": (filename or "audio.webm", data)},
            data={"model": "whisper-large-v3", "language": "pt", "response_format": "verbose_json"},
        )
    resp.raise_for_status()
    body = resp.json()
    text = body.get("text", "").strip()
    segments = body.get("segments") or []
    if segments:
        avg_no_speech = sum(s.get("no_speech_prob", 0) for s in segments) / len(segments)
        if avg_no_speech > 0.7:
            log.info("silence detected (no_speech_prob=%.2f): %r", avg_no_speech, text)
            return ""
    lower = text.lower()
    if len(text) < 60 and any(h in lower for h in WHISPER_HALLUCINATIONS):
        log.info("hallucination filtered: %r", text)
        return ""
    return text


async def extract_filters(query: str) -> dict:
    async with httpx.AsyncClient(timeout=45) as client:
        resp = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": ANTHROPIC_MODEL,
                "max_tokens": 500,
                "messages": [{"role": "user", "content": EXTRACTION_PROMPT + query}],
            },
        )
    resp.raise_for_status()
    text = resp.json()["content"][0]["text"].strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else {}


def fallback_filters(query: str) -> dict:
    """Keyword-based extraction used when the LLM is unavailable."""
    q = _norm(query)
    filters: dict = {"cities": [], "type": None, "operation": None,
                     "bedrooms_min": None, "price_max": None, "price_min": None,
                     "features": [], "summary": "Busca por palavras-chave."}
    for city in CITIES:
        if _norm(city) in q or (city == "Balneário Camboriú" and ("camboriu" in q or re.search(r"\bbc\b", q))):
            filters["cities"].append(city)
    if "casa" in q:
        filters["type"] = "casa"
    elif "apartamento" in q or "apto" in q or "ape" in q.split():
        filters["type"] = "apartamento"
    if "alug" in q or "locacao" in q:
        filters["operation"] = "aluguel"
    elif "compr" in q or "venda" in q or "investi" in q:
        filters["operation"] = "venda"
    beds = re.search(r"(\d+)\s*(quartos?|dormitorios?|suites?)", q)
    if beds:
        filters["bedrooms_min"] = int(beds.group(1))
    million = re.search(r"(\d+(?:[.,]\d+)?)\s*(milhao|milhoes|mi\b)", q)
    thousand = re.search(r"(\d+(?:[.,]\d+)?)\s*mil\b", q)
    if million:
        filters["price_max"] = int(float(million.group(1).replace(",", ".")) * 1_000_000)
    elif thousand:
        filters["price_max"] = int(float(thousand.group(1).replace(",", ".")) * 1_000)
    known = ["frente mar", "vista mar", "perto da praia", "piscina", "varanda gourmet",
             "churrasqueira", "academia", "mobiliado", "pet", "quintal", "home office",
             "cobertura", "alto padrao", "sacada"]
    for feat in known:
        if _norm(feat) in q:
            filters["features"].append("pet friendly" if feat == "pet" else feat)
    return filters


def match_properties(filters: dict) -> list[dict]:
    results = []
    wanted_feats = [_norm(f) for f in filters.get("features") or []]
    for prop in PROPERTIES:
        if filters.get("cities") and prop["city"] not in filters["cities"]:
            continue
        if filters.get("type") and prop["type"] != filters["type"]:
            continue
        if filters.get("operation") and prop["operation"] != filters["operation"]:
            continue
        if filters.get("bedrooms_min") and prop["bedrooms"] < filters["bedrooms_min"]:
            continue
        if filters.get("price_max") and prop["price"] > filters["price_max"]:
            continue
        if filters.get("price_min") and prop["price"] < filters["price_min"]:
            continue
        prop_feats = [_norm(f) for f in prop["features"]] + [_norm(prop["description"])]
        blob = " ".join(prop_feats)
        score = sum(1 for f in wanted_feats if f in blob)
        results.append((score, prop))
    # exige pelo menos 1 feature em comum quando o cliente pediu features
    if wanted_feats:
        strict = [(s, p) for s, p in results if s > 0]
        if strict:
            results = strict
    results.sort(key=lambda pair: (-pair[0], pair[1]["price"]))
    return [dict(p, match_score=s) for s, p in results]


@app.get("/health")
async def health():
    return {"status": "ok", "properties": len(PROPERTIES)}


@app.get("/properties")
async def list_properties():
    return {"results": PROPERTIES, "total": len(PROPERTIES)}


@app.post("/search")
async def search(query: str = Form(None), audio: UploadFile = File(None)):
    transcript = None
    if audio is not None:
        data = await audio.read()
        try:
            transcript = await transcribe_audio(data, audio.filename)
            log.info("transcript (%s, %d bytes): %s", audio.filename, len(data), transcript)
        except Exception:
            log.exception("transcription failed")
            return {"error": "Não consegui entender o áudio. Tenta de novo ou digita o que procura."}
        if not transcript:
            return {"error": "Não captei sua voz 🎙️ — verifica se o navegador está usando o microfone certo e fala de novo, mais perto."}
        query = transcript
    if not query or not query.strip():
        return {"error": "Descreva o imóvel que você procura."}

    try:
        filters = await extract_filters(query)
    except Exception:
        log.exception("LLM extraction failed, using fallback")
        filters = fallback_filters(query)

    # cliente citou teto de preço mas não a operação: valor alto = compra, baixo = aluguel
    if not filters.get("operation") and filters.get("price_max"):
        filters["operation"] = "venda" if filters["price_max"] >= 50000 else "aluguel"

    results = match_properties(filters)
    return {
        "query": query,
        "transcript": transcript,
        "filters": filters,
        "results": results,
        "total": len(results),
    }

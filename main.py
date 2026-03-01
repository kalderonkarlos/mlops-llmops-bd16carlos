# main.py

from fastapi import FastAPI, Query, HTTPException
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)
import torch
import threading

app = FastAPI(title="FastAPI", version="0.1.0")

_lock = threading.Lock()

_sentiment_pipe = None
_zero_shot_pipe = None
_fill_mask_pipe = None
_generate_pipe = None

_summarizer_model = None
_summarizer_tokenizer = None


# =========================
# SENTIMENT
# =========================
def get_sentiment():
    global _sentiment_pipe
    if _sentiment_pipe is None:
        with _lock:
            if _sentiment_pipe is None:
                _sentiment_pipe = pipeline(
                    "sentiment-analysis",
                    model="nlptown/bert-base-multilingual-uncased-sentiment",
                )
    return _sentiment_pipe


# =========================
# ZERO SHOT CLASSIFICATION
# =========================
def get_zero_shot():
    global _zero_shot_pipe
    if _zero_shot_pipe is None:
        with _lock:
            if _zero_shot_pipe is None:
                _zero_shot_pipe = pipeline(
                    "zero-shot-classification",
                    model="facebook/bart-large-mnli",
                )
    return _zero_shot_pipe


# =========================
# FILL MASK
# =========================
def get_fill_mask():
    global _fill_mask_pipe
    if _fill_mask_pipe is None:
        with _lock:
            if _fill_mask_pipe is None:
                _fill_mask_pipe = pipeline(
                    "fill-mask",
                    model="distilroberta-base",
                )
    return _fill_mask_pipe


# =========================
# GENERATE
# =========================
def get_generator():
    global _generate_pipe
    if _generate_pipe is None:
        with _lock:
            if _generate_pipe is None:
                _generate_pipe = pipeline(
                    "text-generation",
                    model="distilgpt2",
                )
    return _generate_pipe


# =========================
# SUMMARIZER (SIN PIPELINE)
# =========================
def get_summarizer_components():
    global _summarizer_model, _summarizer_tokenizer
    if _summarizer_model is None or _summarizer_tokenizer is None:
        with _lock:
            if _summarizer_model is None or _summarizer_tokenizer is None:
                model_name = "google/flan-t5-small"
                _summarizer_tokenizer = AutoTokenizer.from_pretrained(model_name)
                _summarizer_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                _summarizer_model.eval()
    return _summarizer_tokenizer, _summarizer_model


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/saluda")
def saluda():
    return {"Message": "Hola soy Raquel"}


@app.get("/despido")
def despido():
    return {"Message": "Adios soy Raquel"}


@app.get("/sentiment")
def sentiment(text: str = Query(...)):
    pipe = get_sentiment()
    out = pipe(text)
    return {
        "model": "nlptown/bert-base-multilingual-uncased-sentiment",
        "result": out
    }


@app.get("/hf-classify")
def hf_classify(
    text: str = Query(...),
    labels: str = Query(..., description="Labels separados por coma"),
):
    pipe = get_zero_shot()
    candidate_labels = [x.strip() for x in labels.split(",") if x.strip()]
    out = pipe(text, candidate_labels=candidate_labels)

    return {
        "model": "facebook/bart-large-mnli",
        "labels": out.get("labels", []),
        "scores": out.get("scores", [])
    }


@app.get("/hf-summarize")
def hf_summarize(
    text: str = Query(...),
    max_length: int = Query(120),
    min_length: int = Query(30),
):
    tokenizer, model = get_summarizer_components()

    prompt = f"Resume el siguiente texto en pocas frases: {text}"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=max_length,
            min_length=min_length,
            num_beams=4
        )

    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return {
        "model": "google/flan-t5-small",
        "summary": summary
    }


@app.get("/fill-mask")
def fill_mask(text: str = Query(..., description="Debe contener <mask>")):
    if "<mask>" not in text:
        raise HTTPException(
            status_code=422,
            detail="El endpoint requiere exactamente un <mask>. Ejemplo: 'Paris is the <mask> of France.'"
        )

    pipe = get_fill_mask()
    out = pipe(text)

    return {
        "model": "distilroberta-base",
        "result": out
    }


@app.get("/generate")
def generate(
    text: str = Query(...),
    max_new_tokens: int = Query(40),
):
    pipe = get_generator()
    out = pipe(
        text,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.9,
        top_p=0.95,
    )

    return {
        "model": "distilgpt2",
        "result": out
    }
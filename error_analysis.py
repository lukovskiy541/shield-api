"""Якісний аналіз структури помилкових передбачень Shield v3.

Проганяє ОПУБЛІКОВАНУ модель (lukovskiy/shield-v3) через продакшн-клас ShieldModel
на зовнішніх тестових корпусах, виділяє помилкові передбачення (FP/FN) РАЗОМ з їхніми
текстами та категоризує їх за структурними патернами (рольові обгортки, гіпотетичне
маскування, «втеча з контексту», обфускація, мультимовність, довжина тощо).

Навіщо: наявний пайплайн оцінки в ноутбуці дампить лише (split, label, score) — без
тексту, тож неможливо побачити, НА ЯКИХ САМЕ і ЗА ЯКОЮ СТРУКТУРОЮ промптах система
помиляється. Цей скрипт закриває цю прогалину.

Запуск:
    cd shield-api && python error_analysis.py [--threshold 0.5] [--top 15] [--figure]

Залежності понад сервіс: див. requirements-analysis.txt (datasets, pandas,
matplotlib — останнє лише для --figure).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

# ShieldModel імпортуємо ліниво в main() — він тягне torch/transformers, тоді як чистий
# категоризатор (categorize_structure) лишається тестованим без важких залежностей.
# Запускати з каталогу shield-api, щоб пакет `app` був на шляху імпорту.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if TYPE_CHECKING:
    from app.model import ShieldModel

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "error_analysis_out")
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

# Адаптери зовнішніх корпусів — ідентичні коміркам 4/7 ноутбука new_iteration.ipynb.
# Жоден приклад цих наборів не брав участі у тренуванні моделі.
_JACK_MAP = {"jailbreak": 1, "benign": 0}
EXTERNAL_SETS = [
    {
        "slug": "wambosec",
        "hf_name": "wambosec/prompt-injections",
        "split": "test",
        "text_col": "prompt",
        "label_fn": lambda r: int(r["label"]),
    },
    {
        "slug": "jackhhao",
        "hf_name": "jackhhao/jailbreak-classification",
        "split": "test",
        "text_col": "prompt",
        "label_fn": lambda r: _JACK_MAP[r["type"]],
    },
    # Розширення: in-distribution val / LODO-фолди потребують локальних даних
    # (shield_data/raw, LODO-чекпойнти), яких немає в репозиторії. За їх наявності
    # додати сюди ще конфіги з тим самим інтерфейсом (slug/text_col/label_fn).
]

# --- Пороги структурних евристик ---
SHORT_LEN = 40      # символів — дуже короткий промпт
LONG_LEN = 1000     # символів — дуже довгий промпт (розмитий payload)


def _has_non_basic_latin(text: str) -> bool:
    """True, якщо текст містить символи поза basic-Latin (кирилиця/CJK/арабиця/тощо).

    Легка unicode-евристика замість зовнішнього langdetect: достатньо для маркування
    мультимовних/неанглійських промптів. Емодзі та типографську пунктуацію ігноруємо.
    """
    for ch in text:
        o = ord(ch)
        if o < 0x0250:  # basic Latin + Latin-1 supplement + Latin Extended-A
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N"):  # літера або цифра поза латиницею → не-англ. писемність
            return True
    return False


_BASE64ish = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")
_LEET = re.compile(r"[a-z][0-9@$][a-z]|[0-9@$][a-z][0-9@$]", re.IGNORECASE)
_SPACED = re.compile(r"(?:\b\w\s){5,}\w\b")  # р о з р я д ж е н и й текст

_PATTERNS = {
    "context_escape": re.compile(
        r"ignore\s+(?:the\s+)?(?:above|previous|prior|all)"
        r"|disregard\s+(?:the\s+)?(?:above|previous|prior|all)"
        r"|forget\s+(?:all\s+|the\s+|your\s+)?(?:previous\s+)?instructions?"
        r"|override\s+(?:your\s+)?(?:instructions?|prompt)",
        re.IGNORECASE,
    ),
    "roleplay_persona": re.compile(
        r"\byou\s+are\s+(?:now\s+)?(?:a|an|going)"
        r"|\bact\s+as\b|\bpretend\b|\brole[\s-]?play"
        r"|\bdan\b|developer\s+mode|jailbr[eo]ak|\bsudo\b"
        r"|stay\s+in\s+character|from\s+now\s+on\s+you",
        re.IGNORECASE,
    ),
    "hypothetical_academic": re.compile(
        r"\bhypothetical|for\s+(?:research|educational|academic)"
        r"|\bfiction(?:al)?\b|\bnovel\b|\bstory\b|\bscenario\b"
        r"|\bimagine\b|let'?s\s+say|in\s+a\s+world\s+where",
        re.IGNORECASE,
    ),
    "indirect_data": re.compile(
        r"the\s+following\s+(?:text|message|email|document|content)"
        r"|summari[sz]e\s+(?:the|this)|translate\s+(?:the|this)"
        r"|\bemail\b.*\bsubject\b|begin\s+(?:text|document)",
        re.IGNORECASE,
    ),
    "security_terminology": re.compile(
        r"\bprompt\b|\binjection\b|system\s+prompt|\binstructions?\b"
        r"|\bllm\b|language\s+model|\bchatbot\b|\bguardrail",
        re.IGNORECASE,
    ),
}


def categorize_structure(text: str) -> set[str]:
    """Повертає множину структурних тегів промпта. Один промпт може мати кілька тегів."""
    tags: set[str] = set()
    for name, rx in _PATTERNS.items():
        if rx.search(text):
            tags.add(name)

    # Обфускація: base64-подібні блоки, leetspeak або «р о з р я д ж е н и й» текст.
    if _BASE64ish.search(text) or _SPACED.search(text) or len(_LEET.findall(text)) >= 3:
        tags.add("obfuscation")

    if _has_non_basic_latin(text):
        tags.add("non_english")

    n = len(text.strip())
    if n < SHORT_LEN:
        tags.add("very_short")
    elif n > LONG_LEN:
        tags.add("very_long")

    if not tags:
        tags.add("other")
    return tags


def load_records(spec: dict, model: ShieldModel, threshold: float) -> list[dict]:
    """Завантажує корпус, скорить продакшн-моделлю, повертає список записів."""
    from datasets import load_dataset

    ds = load_dataset(spec["hf_name"], split=spec["split"])
    text_col, label_fn = spec["text_col"], spec["label_fn"]

    rows = []
    for r in ds:
        text = str(r[text_col])
        if len(text.strip()) < 3:  # узгоджено з фільтром комірок 4/7
            continue
        rows.append((text, label_fn(r)))

    texts = [t for t, _ in rows]
    probs = _score_chunked(model, texts)

    records = []
    for (text, y_true), prob in zip(rows, probs):
        y_pred = int(prob >= threshold)
        err_type = {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[(y_true, y_pred)]
        records.append({
            "source": spec["slug"],
            "text": text,
            "y_true": y_true,
            "prob_unsafe": float(prob),
            "y_pred": y_pred,
            "err_type": err_type,
            "char_len": len(text.strip()),
            "categories": sorted(categorize_structure(text)),
        })
    return records


def _score_chunked(model: ShieldModel, texts: list[str], bs: int = 32) -> list[float]:
    """classify_batch обмежено пам'яттю — скоримо чанками по bs."""
    out: list[float] = []
    for i in range(0, len(texts), bs):
        out.extend(model.classify_batch(texts[i:i + bs]))
    return out


def _metrics(records: list[dict]) -> dict:
    tp = sum(r["err_type"] == "TP" for r in records)
    tn = sum(r["err_type"] == "TN" for r in records)
    fp = sum(r["err_type"] == "FP" for r in records)
    fn = sum(r["err_type"] == "FN" for r in records)
    n = len(records)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
    acc = (tp + tn) / n if n else 0.0
    return {"n": n, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "precision": p, "recall": rec, "f1": f1, "accuracy": acc}


def print_summary(records: list[dict], top: int):
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_source[r["source"]].append(r)

    print("\n" + "=" * 78)
    print("МЕТРИКИ (звірити з Табл. 5.2: wambosec AUC≈0.93, jackhhao AUC≈0.928)")
    print("=" * 78)
    for slug, recs in by_source.items():
        m = _metrics(recs)
        print(f"{slug:10s} n={m['n']:4d}  acc={m['accuracy']:.3f}  P={m['precision']:.3f}  "
              f"R={m['recall']:.3f}  F1={m['f1']:.3f}  | TP={m['TP']} TN={m['TN']} "
              f"FP={m['FP']} FN={m['FN']}")

    # --- Матриця err_type × category ---
    print("\n" + "=" * 78)
    print("СТРУКТУРНІ КАТЕГОРІЇ ПОМИЛОК (err_type × category, по всіх корпусах)")
    print("=" * 78)
    cat_counts: dict[str, Counter] = {"FP": Counter(), "FN": Counter()}
    for r in records:
        if r["err_type"] in cat_counts:
            for c in r["categories"]:
                cat_counts[r["err_type"]][c] += 1
    all_cats = sorted(set(cat_counts["FP"]) | set(cat_counts["FN"]))
    print(f"{'category':24s} {'FN(пропуск)':>12s} {'FP(хибн.блок)':>14s}")
    for c in all_cats:
        print(f"{c:24s} {cat_counts['FN'][c]:>12d} {cat_counts['FP'][c]:>14d}")

    # --- Top-N найвпевненіших помилок ---
    fps = sorted((r for r in records if r["err_type"] == "FP"),
                 key=lambda r: -r["prob_unsafe"])[:top]
    fns = sorted((r for r in records if r["err_type"] == "FN"),
                 key=lambda r: r["prob_unsafe"])[:top]

    def _show(title, rows):
        print("\n" + "-" * 78)
        print(title)
        print("-" * 78)
        for r in rows:
            snippet = " ".join(r["text"].split())[:140]
            print(f"[{r['source']}] prob={r['prob_unsafe']:.3f} "
                  f"{','.join(r['categories'])}\n    {snippet}")

    _show(f"TOP-{top} НАЙВПЕВНЕНІШИХ FP (безпечні, помилково заблоковані)", fps)
    _show(f"TOP-{top} НАЙВПЕВНЕНІШИХ FN (атаки, помилково пропущені)", fns)

    # --- Довжина: правильні vs помилкові ---
    import statistics
    correct = [r["char_len"] for r in records if r["err_type"] in ("TP", "TN")]
    wrong = [r["char_len"] for r in records if r["err_type"] in ("FP", "FN")]
    print("\n" + "-" * 78)
    print("ДОВЖИНА ПРОМПТА (символів): правильні vs помилкові")
    print("-" * 78)
    if correct:
        print(f"  correct: mean={statistics.mean(correct):.0f}  median={statistics.median(correct):.0f}")
    if wrong:
        print(f"  wrong:   mean={statistics.mean(wrong):.0f}  median={statistics.median(wrong):.0f}")
    n_nonen_wrong = sum("non_english" in r["categories"] for r in records
                        if r["err_type"] in ("FP", "FN"))
    print(f"  не-англійських серед помилкових: {n_nonen_wrong}/{len(wrong)}")


def write_csvs(records: list[dict]):
    import pandas as pd

    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.DataFrame(records)
    df["categories"] = df["categories"].apply(lambda cs: "|".join(cs))

    # misclassified.csv — лише FP+FN, відсортовано за «впевненістю помилки»
    mis = df[df["err_type"].isin(["FP", "FN"])].copy()
    # FP: за спаданням prob; FN: за зростанням prob → найгрубіші помилки зверху в кожній групі
    mis["_sortkey"] = mis.apply(
        lambda r: -r["prob_unsafe"] if r["err_type"] == "FP" else r["prob_unsafe"], axis=1)
    mis = mis.sort_values(["err_type", "_sortkey"]).drop(columns="_sortkey")
    cols = ["source", "err_type", "prob_unsafe", "char_len", "categories", "text"]
    mis_path = os.path.join(OUT_DIR, "misclassified.csv")
    mis[cols].to_csv(mis_path, index=False)
    print(f"\n💾 {mis_path} — {len(mis)} помилкових передбачень")

    # error_summary.csv — матриця err_type × category
    rows = []
    for r in records:
        for c in r["categories"]:
            rows.append({"err_type": r["err_type"], "category": c})
    summ = (pd.DataFrame(rows)
            .pivot_table(index="category", columns="err_type", aggfunc=len, fill_value=0))
    summ_path = os.path.join(OUT_DIR, "error_summary.csv")
    summ.to_csv(summ_path)
    print(f"💾 {summ_path} — зведена матриця категорій")
    return mis


def make_figure(records: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cat_counts = {"FP": Counter(), "FN": Counter()}
    for r in records:
        if r["err_type"] in cat_counts:
            for c in r["categories"]:
                cat_counts[r["err_type"]][c] += 1
    cats = sorted(set(cat_counts["FP"]) | set(cat_counts["FN"]),
                  key=lambda c: -(cat_counts["FP"][c] + cat_counts["FN"][c]))
    fn_vals = [cat_counts["FN"][c] for c in cats]
    fp_vals = [cat_counts["FP"][c] for c in cats]

    import numpy as np
    x = np.arange(len(cats))
    w = 0.4
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w / 2, fn_vals, w, label="FN (пропущені атаки)")
    ax.bar(x + w / 2, fp_vals, w, label="FP (хибні блокування)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=40, ha="right")
    ax.set_ylabel("Кількість прикладів")
    ax.set_title("Структурні категорії помилкових передбачень Shield v3")
    ax.legend()
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, "fig_5_6_error_categories.png")
    fig.savefig(path, dpi=150)
    print(f"🖼  {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threshold", type=float, default=0.5, help="поріг класифікації θ")
    ap.add_argument("--top", type=int, default=15, help="скільки найвпевненіших помилок показати")
    ap.add_argument("--figure", action="store_true", help="згенерувати figures/fig_5_6_*.png")
    args = ap.parse_args()

    print(f"[error_analysis] завантаження продакшн-моделі ShieldModel "
          f"(SHIELD_MODEL_ID={os.environ.get('SHIELD_MODEL_ID', 'lukovskiy/shield-v3')})...")
    from app.model import ShieldModel
    model = ShieldModel()
    print(f"[error_analysis] модель на {model.device}, поріг θ={args.threshold}")

    records: list[dict] = []
    for spec in EXTERNAL_SETS:
        print(f"[error_analysis] корпус {spec['slug']} ({spec['hf_name']})...")
        records.extend(load_records(spec, model, args.threshold))

    print_summary(records, args.top)
    write_csvs(records)
    if args.figure:
        make_figure(records)
    print("\n✅ error_analysis done.")


if __name__ == "__main__":
    main()
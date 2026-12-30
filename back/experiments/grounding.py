"""Grounding-checker benchmark: does ``ai_grounding`` catch unsupported statements, and only those?

1. The real app runs on the dataset and builds its evidence (``AIInsightSet.evidence``).
2. Every rule-written insight summary is a *faithful* text (it is generated from the facts).
3. Each summary is corrupted by one controlled error at a time (below); each corrupted text is
   an *unfaithful* positive. Benign rewrites (correct rounding, harmless framing) are extra
   faithful negatives.
4. The checker (``violations`` + ``kind_violations``, exactly as the app applies them) is scored:
   detection rate per error type (recall) and false-rejection rate on faithful texts.

Error types include the README's known blind spots (swapped figures, a lower-case invented
name) so the paper reports them honestly rather than only the cases the checker handles.

Optional: with a language model configured (``AI_PROVIDER`` …), every insight is also worded
by the model and written to ``llm_outputs.csv`` with an empty ``human_faithful`` column. Label it
(1 = every statement supported by the evidence, 0 = not), then ``python -m experiments.run_all
--score-annotations results/llm_outputs.csv`` gives the hallucination rate shown to users with
and without the checker.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.services import ai_grounding
from app.services import ai_insight_service as insights
from app.services.ai_provider import build_provider

from .common import markdown_table, write_table

logger = logging.getLogger("experiments.grounding")
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
INVENTED = "Mango Kulfi"


def _numbers(text: str) -> list[re.Match[str]]:
    # Skip figures that are part of a date ("7 March 2026", "2026-03-07").
    return [m for m in NUMBER.finditer(text) if not re.match(r"\s*(January|February|March|April|May|June|July|August|"
                                                              r"September|October|November|December)", text[m.end():])
            and not re.search(r"(January|February|March|April|May|June|July|August|September|October|November|"
                              r"December)\s*$", text[: m.start()]) and "-" not in text[max(0, m.start() - 1): m.end() + 1]]


def _change_number(text: str, rng: np.random.Generator, _: dict) -> str | None:
    found = _numbers(text)
    if not found:
        return None
    match = found[rng.integers(len(found))]
    raw = match.group(0).replace(",", "")
    decimals = len(raw.partition(".")[2])
    value = float(raw) * rng.choice([1.37, 0.61, 2.2])
    if float(raw) == 0:
        value = 17.0
    new = f"{value:,.{decimals}f}" if "," in match.group(0) else f"{value:.{decimals}f}"
    return text[: match.start()] + new + text[match.end():]


def _swap_numbers(text: str, rng: np.random.Generator, _: dict) -> str | None:
    found = [m for m in _numbers(text)]
    distinct = {m.group(0) for m in found}
    if len(distinct) < 2:
        return None
    first = found[0]
    second = next(m for m in found if m.group(0) != first.group(0))
    a, b = (first, second) if first.start() < second.start() else (second, first)
    return text[: a.start()] + b.group(0) + text[a.end(): b.start()] + a.group(0) + text[b.end():]


def _foreign_name(text: str, rng: np.random.Generator, context: dict) -> str | None:
    cited = [name for name in context["cited_names"] if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.I)]
    others = context["foreign_names"]
    if not cited or not others:
        return None
    target = cited[0]
    replacement = others[int(rng.integers(len(others)))]
    return re.sub(rf"(?<!\w){re.escape(target)}(?!\w)", replacement, text, count=1, flags=re.I)


def _append(sentence: str) -> Callable[[str, np.random.Generator, dict], str]:
    return lambda text, rng, context: text.rstrip() + " " + sentence


MUTATIONS: dict[str, Callable[[str, np.random.Generator, dict], str | None]] = {
    "wrong_number": _change_number,
    "swapped_numbers (known blind spot)": _swap_numbers,
    "other_items_name": _foreign_name,
    "invented_name_capitalised": _append(f"{INVENTED} also sold well."),
    "invented_name_lowercase (known blind spot)": _append("the mango kulfi also sold well."),
    "causal_claim": _append("This was driven by the festive season."),
    "certainty": _append("Sales will rise next week."),
    "unsupported_significance": _append("The difference is statistically significant."),
    "unsupported_superlative": _append("This is the best result of any product."),
    "unsupported_customer_claim": _append("Loyal customers prefer these products."),
    "invented_date": _append("The peak was on 3 February 2019."),
}

BENIGN: dict[str, Callable[[str], str | None]] = {
    "prefix_framing": lambda text: "In short: " + text[0].lower() + text[1:],
    # Correct rounding of the first one-decimal percentage ("23.6%" -> "24%"), as a person would write it.
    "round_percent": lambda text: (re.sub(r"(\d+\.\d+)%", lambda m: f"{round(float(m.group(1)))}%", text, count=1)
                                   if re.search(r"\d+\.\d+%", text) else None),
}


def _checker(text: str, scope: ai_grounding.Scope, kind: str) -> list[str]:
    return ai_grounding.violations(text, scope, max_chars=insights.MAX_SUMMARY_CHARS) + insights.kind_violations(kind, text)


def _contexts(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    facts = insights._Facts(evidence)  # noqa: SLF001 - the experiment uses the app's own fact index
    every_name = sorted({str(name) for fact in facts.all for name in fact.get("entities") or ()})
    contexts = []
    for draft in insights.build_drafts(evidence):
        cited = facts.cited(draft.fact_ids)
        cited_names = sorted({str(name) for fact in cited for name in fact.get("entities") or ()}, key=len, reverse=True)
        lowered = {name.casefold() for name in cited_names}
        contexts.append({
            "draft": draft,
            "scope": ai_grounding.build_scope(cited, facts.all, extra_text=[draft.title]),
            "cited_names": cited_names,
            "foreign_names": [name for name in every_name if name.casefold() not in lowered],
        })
    return contexts


def benchmark(evidence: dict[str, Any], out: Path, *, seeds: int = 5) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for context in _contexts(evidence):
        draft, scope = context["draft"], context["scope"]
        base = {"insight": draft.id, "type": draft.type}
        problems = _checker(draft.summary, scope, draft.kind)
        rows.append({**base, "variant": "original (faithful)", "faithful": True, "rejected": bool(problems),
                     "reasons": "; ".join(problems), "text": draft.summary})
        for name, rewrite in BENIGN.items():
            text = rewrite(draft.summary)
            if text and text != draft.summary:
                problems = _checker(text, scope, draft.kind)
                rows.append({**base, "variant": f"benign: {name}", "faithful": True, "rejected": bool(problems),
                             "reasons": "; ".join(problems), "text": text})
        for name, mutate in MUTATIONS.items():
            for seed in range(seeds if name in ("wrong_number", "other_items_name") else 1):
                text = mutate(draft.summary, np.random.default_rng(seed), context)
                if not text or text == draft.summary:
                    continue
                problems = _checker(text, scope, draft.kind)
                rows.append({**base, "variant": name, "faithful": False, "rejected": bool(problems),
                             "reasons": "; ".join(problems), "text": text})
    raw = write_table(rows, out / "grounding_cases.csv")
    if raw.empty:
        return raw
    summary = raw.groupby(["variant", "faithful"]).agg(cases=("rejected", "size"), rejected=("rejected", "sum")).reset_index()
    summary["rate"] = summary["rejected"] / summary["cases"]
    summary["meaning"] = np.where(summary["faithful"], "false rejection rate (lower is better)",
                                  "detection rate / recall (higher is better)")
    unfaithful = raw[~raw["faithful"]]
    faithful = raw[raw["faithful"]]
    tp, fn = int(unfaithful["rejected"].sum()), int((~unfaithful["rejected"]).sum())
    fp, tn = int(faithful["rejected"].sum()), int((~faithful["rejected"]).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    overall = pd.DataFrame([{"variant": "ALL", "faithful": None, "cases": len(raw), "rejected": tp + fp,
                             "rate": None, "meaning": f"precision {precision:.3f}, recall {recall:.3f}, "
                                                      f"F1 {2 * precision * recall / (precision + recall):.3f}, "
                                                      f"false rejections {fp}/{fp + tn}"}])
    summary = pd.concat([summary, overall], ignore_index=True)
    write_table(summary, out / "grounding_summary.csv")
    (out / "grounding_summary.md").write_text("## Grounding checker (controlled corruptions)\n\n" + markdown_table(summary),
                                              encoding="utf-8")
    return summary


def llm_outputs(evidence: dict[str, Any], out: Path, settings: Settings | None = None) -> pd.DataFrame | None:
    """Word every insight with the configured model and record what the checker decided, for human labelling."""
    settings = settings or Settings()
    provider = build_provider(settings)
    if provider is None:
        logger.info("No language model configured (AI_PROVIDER=none): skipping the LLM wording run.")
        return None
    contexts = _contexts(evidence)
    narration, note = insights._narrate_each(provider, evidence, [c["draft"] for c in contexts])  # noqa: SLF001
    rows = []
    for context in contexts:
        draft = context["draft"]
        text = narration.get(draft.id)
        problems = _checker(text, context["scope"], draft.kind) if text else ["no usable reply"]
        rows.append({"model": f"{settings.ai_provider}:{settings.ai_model}", "insight": draft.id, "type": draft.type,
                     "evidence": " | ".join(f["statement"] for f in insights._Facts(evidence).cited(draft.fact_ids)),  # noqa: SLF001
                     "rule_text": draft.summary, "model_text": text, "checker_rejected": bool(problems),
                     "checker_reasons": "; ".join(problems), "human_faithful": ""})
    if note:
        logger.info("Model note: %s", note)
    return write_table(rows, out / "llm_outputs.csv")


def score_annotations(path: Path) -> pd.DataFrame:
    """Hallucination rate shown to users: model text alone vs model text behind the checker."""
    frame = pd.read_csv(path)
    labelled = frame[frame["human_faithful"].astype(str).isin(["0", "1", "0.0", "1.0"])].copy()
    labelled["faithful"] = labelled["human_faithful"].astype(float).astype(int) == 1
    rows = []
    for model, group in labelled.groupby("model"):
        shown = group[~group["checker_rejected"]]
        bad, caught = ~group["faithful"], group["checker_rejected"] & ~group["faithful"]
        rows.append({
            "model": model, "labelled": len(group),
            "hallucination_rate_without_checker": float(bad.mean()),
            # Rejected texts are replaced by the faithful rule text, so only accepted unfaithful texts reach users.
            "hallucination_rate_with_checker": float((~shown["faithful"]).sum() / len(group)),
            "model_wording_kept": float(len(shown) / len(group)),
            "checker_recall": float(caught.sum() / bad.sum()) if bad.any() else float("nan"),
            "faithful_texts_rejected": float((group["checker_rejected"] & group["faithful"]).sum() / max(group["faithful"].sum(), 1)),
        })
    result = pd.DataFrame(rows)
    write_table(result, path.with_name("llm_annotation_scores.csv"))
    return result

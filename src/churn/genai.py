"""Optional Step 9: Generative AI helpers.

Two small features use a large language model (LLM):

1. ``explain_risk``: turns a customer's churn score and SHAP drivers into a short,
   plain-English note for the CRM / voucher team ("why is this shopper at risk and
   what should we send?").
2. ``summarize_eda``: turns the numbers in ``reports/results.json`` into a short
   EDA summary for non-technical readers.

Both call Claude through the official ``anthropic`` SDK when credentials are available
(``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile). Without credentials, or if the
call fails, they fall back to a deterministic template so the project still runs
offline, in CI and in the demo. Every LLM answer is checked with ``unsupported_numbers``:
any number in the text that is not in the facts we sent is flagged, because LLMs can
invent figures.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

MODEL = os.getenv("CHURN_LLM_MODEL", "claude-opus-5-5")
EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "docs" / "genai" / "examples"

SYSTEM_EXPLAIN = (
    "You write short notes for the customer-retention (CRM) team of a Southeast Asian online "
    "marketplace similar to Shopee or Lazada. You are given one customer's churn-risk score and "
    "the main factors from a SHAP explanation. Write 3 to 4 plain sentences for a non-technical "
    "reader: how risky the customer is, the top reasons in everyday words, and one concrete "
    "retention action that fits those reasons (for example a free-shipping voucher, bonus coins, "
    "resolving a complaint first, or a second-order welcome voucher). Use only the numbers given "
    "to you. Do not invent figures, names or policies. Do not mention SHAP or model internals."
)

SYSTEM_EDA = (
    "You summarise exploratory data analysis results for a non-technical manager at a Southeast "
    "Asian online marketplace. Write 5 short bullet points in plain English. Use only the numbers "
    "in the facts provided, copied exactly. Do not add any number that is not in the facts."
)

# Neutral plain-English names for model inputs (sent to the LLM).
NAMES = {
    "AddressesPerTenureMonth": "saved delivery addresses per month on the platform",
    "Tenure": "months on the platform", "IsNewCustomer": "new-customer flag (first month)",
    "Complain": "complaint last month (1 = yes)", "NewAndComplained": "complained while new (1 = yes)",
    "WarehouseToHome": "distance from warehouse (km)", "CityTier": "city tier (1 = metro, 3 = provincial)",
    "SatisfactionScore": "satisfaction score", "CashbackPerOrder": "cashback (coins) per order",
    "CashbackAmount": "cashback (coins) last month", "NumberOfDeviceRegistered": "registered devices",
    "DaySinceLastOrder": "days since last order", "OrderCount": "orders last month",
    "CouponUsed": "vouchers used last month", "CouponsPerOrder": "vouchers per order",
    "TenureStage": "lifecycle stage", "PreferedOrderCat": "main shopping category",
    "PreferredPaymentMode": "payment method", "PreferredLoginDevice": "login device",
    "NumberOfAddress": "saved delivery addresses", "HourSpendOnApp": "hours on the app",
    "OrderAmountHikeFromlastYear": "order value growth vs last year (%)",
}

# Directional reasons, used by the offline template only for customers above the cut-off.
PLAIN = {
    "AddressesPerTenureMonth": "added many delivery addresses for how new the account is",
    "Tenure": "is a new customer (short time on the platform)",
    "IsNewCustomer": "is in their first month or so",
    "Complain": "filed a complaint last month",
    "NewAndComplained": "complained while still new",
    "WarehouseToHome": "lives far from the warehouse (slow, costly delivery)",
    "CityTier": "lives outside the main cities",
    "SatisfactionScore": "gave an unusual satisfaction score",
    "CashbackPerOrder": "gets little cashback (coins) per order",
    "CashbackAmount": "gets little cashback (coins) overall",
    "NumberOfDeviceRegistered": "uses many devices",
    "DaySinceLastOrder": "has not ordered recently",
    "OrderCount": "orders rarely",
    "CouponUsed": "uses few vouchers",
    "CouponsPerOrder": "relies on vouchers per order",
    "TenureStage": "is early in the customer lifecycle",
    "PreferedOrderCat": "mostly buys in a high-churn category",
    "PreferredPaymentMode": "uses a payment method linked to higher churn",
    "PreferredLoginDevice": "logs in on a device linked to higher churn",
    "MaritalStatus": "",
}

ACTION = {
    "Complain": "resolve the complaint first (fast refund or return), then follow up",
    "NewAndComplained": "resolve the complaint first (fast refund or return), then follow up",
    "WarehouseToHome": "send a free-shipping voucher",
    "CityTier": "send a free-shipping voucher",
    "AddressesPerTenureMonth": "verify the account and offer a small second-order voucher, not a big discount",
    "Tenure": "send a second-order welcome voucher",
    "IsNewCustomer": "send a second-order welcome voucher",
    "TenureStage": "send a second-order welcome voucher",
    "CashbackPerOrder": "add bonus coins on the next order",
    "CashbackAmount": "add bonus coins on the next order",
}


@dataclass
class GenAIResult:
    text: str
    source: str                      # "llm:<model>" or "template"
    prompt: str = ""
    unsupported_numbers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"text": self.text, "source": self.source, "prompt": self.prompt,
                "unsupported_numbers": self.unsupported_numbers}


def _base_feature(name: str) -> str:
    """'PreferedOrderCat_Mobile Phone' -> 'PreferedOrderCat'; 'Tenure_missing' -> 'Tenure'."""
    for key in sorted(set(PLAIN) | set(NAMES), key=len, reverse=True):
        if name == key or name.startswith(key + "_"):
            return key
    return name


def _numbers(text: str) -> set[str]:
    """Numbers in a text, normalised so that '30', '30.0' and '3,0' style variants compare equal."""
    out = set()
    for n in re.findall(r"\d[\d,]*\.?\d*", text):
        n = n.rstrip(".").replace(",", "")
        out.add(f"{float(n):g}")
    return out


def unsupported_numbers(answer: str, facts: str) -> list[str]:
    """Numbers that appear in the LLM answer but not in the facts we gave it (possible hallucinations)."""
    allowed = _numbers(facts)
    allowed |= {f"{float(n) * 100:g}" for n in allowed if float(n) < 1}  # 0.7 -> 70 (%)
    return sorted(n for n in _numbers(answer) if n not in allowed and len(n.replace(".", "")) > 1)


def _call_llm(system: str, prompt: str, max_tokens: int = 1024) -> str | None:
    """Call Claude; return None if the SDK, credentials or the network are not available."""
    if os.getenv("CHURN_GENAI_OFFLINE") == "1":
        return None
    try:
        import anthropic
    except ImportError:
        return None
    try:
        client = anthropic.Anthropic()
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception:  # no credentials, no network, rate limit...: fall back to the template
        return None
    if response.stop_reason == "refusal":
        return None
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return text or None


def prompt_key(system: str, prompt: str) -> str:
    return hashlib.sha256((system + "\n---\n" + prompt).encode("utf-8")).hexdigest()[:16]


def _saved_example(system: str, prompt: str) -> dict | None:
    """A previously generated Claude answer for exactly this prompt (committed under docs/genai/examples)."""
    key = prompt_key(system, prompt)
    for f in EXAMPLES_DIR.glob("*.json"):
        ex = json.loads(f.read_text(encoding="utf-8"))
        if ex.get("key") == key:
            return ex
    return None


def _generate(system: str, prompt: str, facts: str, fallback: str) -> GenAIResult:
    """Live Claude call -> saved Claude answer for the same prompt -> deterministic template."""
    answer = _call_llm(system, prompt)
    if answer is not None:
        return GenAIResult(answer, f"llm:{MODEL}", prompt, unsupported_numbers(answer, facts))
    ex = _saved_example(system, prompt)
    if ex is not None:
        return GenAIResult(ex["output"], f"saved:{ex['model']}", prompt, unsupported_numbers(ex["output"], facts))
    return GenAIResult(fallback, "template", prompt)


def risk_facts(probability: float, threshold: float, drivers: list[tuple[str, float]],
               customer: dict | None = None) -> str:
    """The exact facts the LLM is allowed to use, as plain text."""
    lines = [f"Churn risk score: {probability:.2f} (0 = will stay, 1 = will leave)",
             f"Voucher cut-off: {threshold:.2f}",
             f"Flagged for retention: {'yes' if probability >= threshold else 'no'}",
             "Factors that raise this customer's risk, strongest first:"]
    def strength(v: float) -> str:
        return "strong" if v >= 1.5 else "moderate" if v >= 0.5 else "small"
    lines += [f"- {NAMES.get(_base_feature(f), _base_feature(f))} ({strength(v)} effect)" for f, v in drivers]
    if customer:
        keep = {k: v for k, v in customer.items() if v is not None and k in
                ("Tenure", "Complain", "NumberOfAddress", "WarehouseToHome", "CityTier",
                 "PreferedOrderCat", "CashbackAmount", "OrderCount", "DaySinceLastOrder")}
        lines.append("Customer details: " + ", ".join(f"{k}={v}" for k, v in keep.items()))
    return "\n".join(lines)


def template_explanation(probability: float, threshold: float, drivers: list[tuple[str, float]]) -> str:
    level = "high" if probability >= 0.5 else "moderate" if probability >= threshold else "low"
    bases = list(dict.fromkeys(_base_feature(f) for f, _ in drivers))
    reasons = [PLAIN[b] for b in bases if PLAIN.get(b)]
    priority = ["Complain", "NewAndComplained"] + bases  # an open complaint always comes first
    action = next((ACTION[b] for b in priority if b in bases and b in ACTION), "send a standard retention voucher")
    if probability < threshold:
        return (f"This customer's churn risk is low ({probability:.0%}), below the {threshold:.0%} cut-off. "
                "No voucher is needed this month.")
    why = "; ".join(reasons[:3]) if reasons else "a mix of small factors"
    return (f"This customer has a {level} churn risk ({probability:.0%}), above the {threshold:.0%} cut-off. "
            f"Main reasons: the customer {why}. Suggested action: {action}.")


def explain_risk(probability: float, threshold: float, drivers: list[tuple[str, float]],
                 customer: dict | None = None) -> GenAIResult:
    """Plain-English explanation of one customer's churn risk for the CRM team."""
    facts = risk_facts(probability, threshold, drivers, customer)
    prompt = f"Explain this customer's churn risk to the retention team.\n\n{facts}"
    return _generate(SYSTEM_EXPLAIN, prompt, facts, template_explanation(probability, threshold, drivers))


def eda_facts(results: dict) -> str:
    """Pull the headline EDA numbers out of reports/results.json."""
    nd = results["near_duplicates"]
    corr = results["corr_with_churn"]
    top = list(corr.items())[:5]
    return "\n".join([
        f"Customers after removing exact duplicates: {results['split']['train'] + results['split']['test']}",
        f"Churn rate in training data: {results['split']['train_churn']:.1%}",
        f"Customers in near-duplicate groups: {nd['customers_in_multi_row_groups']} of {nd['customers']}",
        "Strongest correlations with churn (Spearman): " + ", ".join(f"{k} {v:+.2f}" for k, v in top),
        f"Final model test ROC-AUC: {results['test_metrics_at_threshold']['roc_auc']:.3f}",
        f"Final model test PR-AUC: {results['test_metrics_at_threshold']['pr_auc']:.3f}",
    ])


def summarize_eda(results: dict) -> GenAIResult:
    facts = eda_facts(results)
    prompt = f"Summarise these findings for a manager.\n\n{facts}"
    return _generate(SYSTEM_EDA, prompt, facts, "\n".join(f"- {line}" for line in facts.splitlines()))


if __name__ == "__main__":  # python -m churn.genai  -> EDA summary from reports/results.json
    from .config import project_path
    res = json.loads(project_path("reports/results.json").read_text())
    print(json.dumps(summarize_eda(res).to_dict(), indent=2))

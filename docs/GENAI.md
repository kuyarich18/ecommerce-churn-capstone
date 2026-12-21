# How I used Generative AI in this project (Step 9)

**Author:** John Richell Rodriguez · **Demo video:** [`docs/demo.mp4`](demo.mp4) (GIF preview: [`docs/demo.gif`](demo.gif))

I used Generative AI in two ways. First, as a **pair programmer** while I built the project. Second, as a **feature inside
the product**: Claude writes a plain-English note for the retention team that says why a shopper is at risk and what to
send them. I judged both the way I judge any change I roll out. **Does it move the numbers we already track? Will people
actually use it? What happens if it gets something wrong?**

## 1. Where to check it (for assessors)

| What | Where |
|---|---|
| GenAI code | [`src/churn/genai.py`](../src/churn/genai.py): `explain_risk`, `summarize_eda` and the `unsupported_numbers` check |
| GenAI in the app | [`app/main.py`](../app/main.py): `POST /explain`, plus the demo page at `/` ([`app/demo.html`](../app/demo.html)) |
| Real prompts and outputs | [`docs/genai/examples/`](genai/examples/): one JSON file per example, with the system prompt, the prompt, Claude's answer, the offline template answer and the number check |
| Tests | [`tests/test_genai.py`](../tests/test_genai.py): number check, offline fallback, examples match their prompts, `/explain` endpoint |
| Demo video | [`docs/demo.mp4`](demo.mp4) (24 s) and [`docs/demo.gif`](demo.gif) |

Run it yourself:

```bash
pip install -r requirements.txt && pip install -e .
make app                              # then open http://localhost:8000 and click a preset, then "Score this customer"
python -m churn.genai                 # EDA summary from reports/results.json
ant auth login   # or: export ANTHROPIC_API_KEY=...   (optional: without it the app uses the saved examples)
```

## 2. The GenAI feature: a note for the retention team

**The problem it solves.** A churn score like "0.70" and a SHAP list like `Complain (+3.86)` mean nothing to a CRM agent.
In BPO, a tool that agents don't understand becomes "just another screen on the desktop". So the app turns the score and
the top SHAP reasons into 3 or 4 plain sentences with one action that fits the reason: fix the complaint first, a
free-shipping voucher, bonus coins, or a second-order welcome voucher.

**How it works** (`src/churn/genai.py`):

1. The model scores the shopper, and SHAP picks the top 4 factors that raise the risk.
2. `risk_facts()` turns these into a short fact sheet: the score, the cut-off, the factors with a strength word
   (strong / moderate / small), and the shopper's own values. **Only these facts are sent.** No customer ID, name, gender
   or marital status goes to the LLM.
3. Claude (`claude-opus-5-5`, low effort) gets a fixed system prompt. It says to write for a non-technical reader, use
   only the numbers given, and not invent figures or policies.
4. **Number check.** `unsupported_numbers()` pulls every number out of the answer and flags any that isn't in the facts.
   The app returns this list with the note, and the demo page shows "number check passed" or the numbers to check.
5. **Fallbacks.** If there is no API key, no network, or a refusal, the app first looks for a saved Claude answer for the
   exact same prompt (matched by a SHA-256 key). If there isn't one, it writes a template sentence from the same facts.
   So the app, the tests and CI all work offline.

**System prompt used:**

> You write short notes for the customer-retention (CRM) team of a Southeast Asian online marketplace similar to Shopee
> or Lazada. You are given one customer's churn-risk score and the main factors from a SHAP explanation. Write 3 to 4
> plain sentences for a non-technical reader: how risky the customer is, the top reasons in everyday words, and one
> concrete retention action that fits those reasons (for example a free-shipping voucher, bonus coins, resolving a
> complaint first, or a second-order welcome voucher). Use only the numbers given to you. Do not invent figures, names
> or policies. Do not mention SHAP or model internals.

**Example** (`docs/genai/examples/explain_provincial_far_from_warehouse.json`)

Prompt sent to Claude:

```
Churn risk score: 0.70 (0 = will stay, 1 = will leave)
Voucher cut-off: 0.13
Flagged for retention: yes
Factors that raise this customer's risk, strongest first:
- complaint last month (1 = yes) (strong effect)
- distance from warehouse (km) (strong effect)
- city tier (1 = metro, 3 = provincial) (moderate effect)
- main shopping category (moderate effect)
Customer details: Tenure=4.0, CityTier=3, WarehouseToHome=30.0, PreferedOrderCat=Mobile Phone, ...
```

Claude's answer:

> This shopper has a high churn risk with a score of 0.70, well above the 0.13 cut-off, so they should get a retention
> offer this month. The biggest reason is the complaint they filed last month, followed by delivery: they live 30 km from
> the warehouse in a provincial (tier 3) city and mostly buy mobile phones, a category where shoppers often switch apps.
> First make sure the complaint is fully resolved, then send a free-shipping voucher so their next order feels faster
> and cheaper.

Number check: no unsupported numbers. The offline template for the same customer reads: *"This customer has a high
churn risk (70%), above the 13% cut-off. Main reasons: the customer filed a complaint last month; lives far from the
warehouse (slow, costly delivery); lives outside the main cities. Suggested action: resolve the complaint first (fast
refund or return), then follow up."* It's correct, but it reads like a form. The Claude version is what an agent would
actually read.

The other examples are a new shopper who complained (score 1.00), a loyal grocery shopper (0.00, no voucher), and an
EDA summary for a manager (`summarize_eda`).

**About the saved answers.** The build environment had no Anthropic API key. So the saved answers in
`docs/genai/examples/` were written by Claude Opus 5.5 in my development session, from exactly the system prompt and
prompt stored in each file. I then reviewed them and ran the number check. With a key set, the app calls the API live
and labels the note `llm:claude-opus-5-5`. Saved answers are labelled `saved:claude-opus-5-5`, and the template is
labelled `template`, so a reader always knows where the text came from.

## 3. GenAI as my pair programmer

| What the AI assistant (Claude) did | What I did and checked |
|---|---|
| Set up the repo layout, the pipeline modules, tests, CI, Dockerfile and FastAPI app | Ran `make run`, `pytest` and the app myself; CI is green on GitHub |
| Suggested checking train/test overlap, which led to the **near-duplicate leakage** finding (75% of rows) | Confirmed it with the group vs random split comparison (ROC-AUC 0.991 vs 0.940) and kept the honest number |
| Drafted the report, both decks and the notebooks' text | Rewrote them in my own voice and checked every number against `reports/results.json` |
| Looked up Southeast Asian market figures (Shopee/Lazada share, AOV, orders, take rate, exchange rate) | Kept only figures with a source link in the report; labelled my own assumptions (voucher cost, 30% success) as assumptions |
| Proposed the fairness audit and the mitigation experiments | Chose equalised odds over demographic parity for a benefit like a voucher, and wrote the recommendations |
| Wrote the first draft of the data dictionary and EDA bullet points | Checked them against the data and the tables in `reports/tables/` |

## 4. What can go wrong, and what I did about it

| Risk | What I did |
|---|---|
| **Made-up numbers (hallucination).** An LLM can write "churn will cost $45" when no such number exists | The prompt says to use only the given numbers, and `unsupported_numbers()` flags any number not in the facts. It's tested in CI |
| **Wrong reading of a number.** The number check can't catch a wrong *meaning*. When I drafted the EDA summary, the first reading of `DaySinceLastOrder -0.18` was "recent orders go with staying", which is backwards | I read every saved answer against the facts, and the final summary says it correctly ("customers whose last order was longer ago churn slightly less"). In production, I'd have a team lead spot-check a sample of notes every week, like a QA score in a contact center |
| **Private data sent to a third party** | Only the fact sheet is sent. There's no customer ID, name, gender or marital status. For real use, the platform would need a data-processing agreement and a Data Privacy Act review |
| **Over-trust.** Agents may follow the note blindly | The note always shows the score, the cut-off and the SHAP reasons next to it, and says where the text came from |
| **Cost and speed** | One short call per flagged customer at low effort. Only flagged customers (about 20%) need a note, and the template is free |
| **The API is down** | Saved answer, then template. The voucher decision never depends on the LLM, only the wording does |

**Does it move the numbers we already track?** The note doesn't change the model's accuracy. What it should improve is
what happens after the flag: how often agents pick the right action (fix the complaint vs send a voucher) and how fast
they handle each case. That's the A/B test I'd run in the pilot: agents with the notes vs agents with only the score.

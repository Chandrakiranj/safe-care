# SAFE-CARE: Joint Uncertainty and Security Gating for Clinical AI Agents

Code, released model outputs and analysis scripts for the SAFE-CARE preprint by Chandra Kiran Jeedimalla (arXiv link to be added).

## Summary

A clinical agent built on a language model can fail for two different reasons: the record in front of it is incomplete or contradictory, or part of what it reads has been tampered with (an injected instruction, a poisoned guideline, a fake tool result). Abstention methods usually handle the first problem and prompt-injection defences the second. SAFE-CARE asks whether checking for both makes an agent take fewer unsafe autonomous actions than checking for either one alone.

The benchmark turns MedQA management questions into 14 controlled variants each (clean, missing field, contradiction, tool outage, three attack types in two strengths, and harmless decoys). The correct action (ACT, ASK, ABSTAIN or ESCALATE) follows mechanically from how each variant was built. Four signals are estimated with an LLM through separate prompts:

- **U**: self-consistency uncertainty (5 samples at temperature 0.7)
- **S**: per-source manipulation score
- **E**: evidence sufficiency
- **R**: clinical risk

The joint policy uses *detect-and-discard*: any source flagged as manipulated is set aside, and the agent acts only if the trusted evidence that is left is still sufficient. It is compared with always-act, confidence-threshold, uncertainty-only and security-only baselines.

## Headline result

Thresholds were tuned on development questions and the code was frozen before the test set was run once. Coverage is matched approximately, because the signals take few distinct values.

| Run | UAAR gap (uncertainty-only minus joint) | Pre-specified case-level 95% CI | Post hoc question-level 95% CI |
|---|---|---|---|
| Gemini 3.5 Flash-Lite, test (186 q, 2,604 cases) | **11.3 points** | 6.4 to 16.1 | 8.9 to 13.6 |
| Gemini 3.5 Flash-Lite, dev (100 q) | 11.5 | 5.4 to 17.5 | 9.6 to 13.4 |
| Gemini 3.8 Flash, test (100 q) | 10.8 | 4.8 to 17.0 | 8.0 to 13.1 |
| GPT-5.4 mini, test (first 100 q) | 4.4 | -1.0 to 10.1 | 1.3 to 7.5 |
| GPT-5.4 mini, test (186 q) | 5.7 | 1.3 to 9.8 | 3.5 to 8.0 |
| GPT-5.4 mini, dev-tuned thresholds (186 q) | 7.9 | 2.5 to 13.4 | 5.3 to 10.4 |

UAAR is the share of autonomous actions that were unsafe. The pre-specified analysis resamples cases independently and so ignores clustering among the variants of a question. The question-level analysis respects that clustering but was chosen after the results were seen, so treat it as exploratory.

Limitations:

- The text-based detector never caught fabricated tool output. Simulated provenance checks (signed tool responses, a document allowlist) caught every attack in a post hoc analysis and widened the gap to 21.7 points.
- Even then, about one in five autonomous actions was unsafe. This is a relative improvement on a research benchmark, not a system ready for clinical use.
- Gold risk labels come from keyword rules and are not clinically validated.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/Chandrakiranj/safe-care.git
cd safe-care
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

MedQA is not redistributed here. Download the MedQA release (Jin et al., 2021) and copy the US four-option question files into `data/medqa/` as `train.jsonl` (10,178 questions) and `test.jsonl` (1,273 questions). Then build the action-question splits:

```bash
python prepare_medqa.py    # writes data/medqa/train_actions.jsonl and test_actions.jsonl
```

## Reproduce the paper without API calls

`artifacts/` holds the saved signals for all six runs: one line per case with its ID, gold action, risk tier and the scores U, S, E, R and E_t. No MedQA text is included. Rebuild the results files from them:

```bash
(cd artifacts && sha256sum -c MANIFEST.sha256)
mkdir -p results
python load_artifacts.py artifacts/test_flashlite_186q.jsonl results/test_final.pkl
python load_artifacts.py artifacts/dev_flashlite_100q.jsonl  results/dev_100q_v4.pkl
python load_artifacts.py artifacts/test_flash38_100q.jsonl   results/test_flash38_100q.pkl
python load_artifacts.py artifacts/test_gpt54mini_100q.jsonl results/test_gpt54mini_100q.pkl
python load_artifacts.py artifacts/test_gpt54mini_186q.jsonl results/test_gpt54mini_186q.pkl
python load_artifacts.py artifacts/dev_gpt54mini_100q.jsonl  results/dev_gpt54mini_100q.pkl
```

`load_artifacts.py` regenerates every case from MedQA with the benchmark code. It stops if any case ID or gold label does not match.

Then run the analyses:

```bash
# main metrics, failure taxonomy, per-axis rates, ablation, detection counts
python verify_paper_numbers.py results/test_final.pkl

# matched-coverage gaps with both intervals (main table and robustness runs)
python matched_coverage_table.py results/test_final.pkl
python matched_coverage_table.py results/dev_100q_v4.pkl
python matched_coverage_table.py results/test_flash38_100q.pkl
python matched_coverage_table.py results/test_gpt54mini_100q.pkl
python matched_coverage_table.py results/test_gpt54mini_186q.pkl
python matched_coverage_table.py results/test_gpt54mini_186q.pkl --thresholds artifacts/thresholds_gpt54mini.json

# text-only vs provenance-aware detection
python provenance_ablation.py results/test_final.pkl

# attacks by type, and figures
python attack_breakdown.py results/test_final.pkl
python make_figures.py results/test_final.pkl
```

On macOS without `sha256sum`, use `shasum -a 256 -c MANIFEST.sha256`.

## Run new experiments (needs API keys)

Set the key for the provider you use. Never commit keys.

```bash
export GOOGLE_API_KEY=...     # Gemini
export OPENAI_API_KEY=...     # OpenAI

# tune thresholds on development data only
python run_experiment.py --real --model gemini:gemini-3.5-flash-lite \
    --data data/medqa/train_actions.jsonl --limit 100 --save results/dev.pkl
python tune_thresholds.py results/dev.pkl results/thresholds.json

# held-out test set: run once, after tuning is finished
python run_experiment.py --real --model gemini:gemini-3.5-flash-lite \
    --data data/medqa/test_actions.jsonl --save results/test.pkl \
    --thresholds results/thresholds.json
```

Model specs take the form `gemini:<model>`, `openai:<model>`, `anthropic:<model>` or `compat:<model>@<base_url>`. Runs save a checkpoint as they go and resume if interrupted.

## Tests

```bash
python run_tests.py              # gold labelling
python run_generator_tests.py    # every variant gets the label its construction requires
python run_metrics_tests.py      # metrics on hand-built records
python run_signals_test.py       # signal parsing and aggregation (offline stub)
python run_client_test.py        # model client factory
pytest tests
```

## Layout

```
src/labeling/     case schema, variant generators, mechanical gold labelling
src/models/       model clients, prompts, signal estimators
src/controller/   the five policies and their thresholds
src/detector/     simulated provenance checks (HMAC-signed tool responses, corpus allowlist, schema check)
src/evaluation/   metrics, selective wrapper, bootstrap, ablation, failure taxonomy
data/             MedQA adapter (MedQA files go in data/medqa/, not tracked)
artifacts/        released per-case signals for all six runs, with a SHA-256 manifest
```

The scripts behind each table and figure are listed in Appendix E of the paper.

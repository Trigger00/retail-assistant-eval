# Retail Assistant Evaluation

**When should a retail assistant ask for help?** This project tests what happens between a customer question and a saved response. A bilingual classifier chooses a service. A review threshold defers uncertain requests. A separate check verifies proposed facts against a catalog snapshot before writing them once.

[Read the one-page study](docs/Retail_Assistant_Evaluation.pdf) · [Download the interactive report](docs/index.html) · [Inspect every prediction](results/routes.csv) · [Review the Python checks](assistant_eval/evidence.py)

Open the HTML locally and switch between **Route every query** and **Allow review**. Inspect the two mistakes that remain. Try the Spanish and English filters. The report works offline.

## What changes when the model can defer?

| Policy on the same 80 synthetic questions | Correct routes | Wrong routes | Sent for review |
| --- | ---: | ---: | ---: |
| Always choose the most likely service | 58 | 22 | 0 |
| Defer when the score is below 0.60 | 50 | 2 | 28 |

The threshold reduced wrong routes by 20 but also deferred eight questions the original policy had routed correctly. Of the 28 deferred, 14 were valid single-service requests. The other 14 were unsupported or mixed. Review capacity matters.

The assistant can check available stock, current item price, delivery lead time and the return window. It cannot change an address. The question *I'd like to change my shipping address* still goes to delivery with a score of 0.742. A second failure mixes price and delivery. These cases show why an intent score alone is insufficient.

## Two separate experiments

**Routing.** A scikit-learn logistic regression model uses word and character TF-IDF features. The [synthetic data](data/questions.psv) contains 129 pairs of English and Spanish questions. Both languages in each pair stay in the same split. The 128 training examples cover four services. The 50 validation and 80 test examples also include requests for human review. The model never trains on the two evaluation partitions.

The [validation sweep](results/validation.csv) scores thresholds from 0.25 to 1.00 in steps of 0.05. A wrong automatic decision costs five points, deferring a supported request costs one, and other outcomes cost zero. The minimum was 21 points at 0.60. The same policy incurred 24 points on the test set. These costs are illustrative. The scores have not been probability-calibrated.

**Fact checks and storage.** A distinct [fault matrix](results/contracts.csv) starts with 16 valid numeric responses across four item-location combinations and four services. It changes one property at a time. The check caught all 128 injected errors across eight categories, including the wrong store, price, product, unit, intent or snapshot, unrecognized fields and stale evidence. Resending all 16 valid requests left 16 rows in a local SQLite ledger.

The second experiment uses structured proposals, including deliberately flawed ones. It cannot assess arbitrary prose, correct a misrouted intent or estimate how often a real language model invents facts. No live language model or cloud account is needed.

## Reproduce the studies

Use Python 3.12 and a virtual environment in the repository root.

~~~sh
python -m venv .venv
# On macOS or Linux
source .venv/bin/activate
# On Windows PowerShell, use .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m assistant_eval evaluate
~~~

The last command writes the HTML, individual decisions, validation grid and summary to `build/`. The GitHub Actions workflow repeats the tests and compares the summary with the checked-in results. Floating-point scores may vary slightly across platforms.

## Try a wrong answer and a retry

The sample customer asks in Spanish for the price of tea. The proposal quotes 595 cents, a valid price at the north store. The trusted context selects the central store, where it costs 550 cents. Run these commands against a fresh SQLite file.

~~~sh
python -m assistant_eval check data/wrong-price.json --db demo.sqlite
python -m assistant_eval check data/valid.json --db demo.sqlite
python -m assistant_eval check data/valid.json --db demo.sqlite
~~~

The expected sequence is `wrong_value`, `stored`, `already_stored`. The first rejection leaves the request ID available for a correct reply. Changing the content of a previously approved request causes a conflict.

## Design boundaries

- The application supplies customer context, the source of record, the effective clock and request identifiers. The reply proposal is the untrusted input. The CLI uses a frozen request envelope so the demonstration can run offline.
- Prices use integer cents. The validator checks exact field names, value types, units, item, store, intent and snapshot. It accepts catalog facts up to 15 simulated minutes old and rejects records dated in the future.
- Only values reconstructed from the catalog are written to the output ledger. A unique request ID handles a retry. No customer-facing text or live calls are generated.
- The project retrains a tiny model during each CLI invocation for ease of reproduction. A service would load a versioned model, protect request context, obtain the current time independently and define a retention policy.
- Real evaluation would require representative, independently labeled questions, measured review costs and human assessment of generated text. The paired sample is too small to infer a language advantage.

Luis Bernabel Lozano · [GitHub](https://github.com/Trigger00) · [LinkedIn](https://www.linkedin.com/in/luis-b-aba38357/)

Independent project with AI assistance. All examples, prices and store records are synthetic.

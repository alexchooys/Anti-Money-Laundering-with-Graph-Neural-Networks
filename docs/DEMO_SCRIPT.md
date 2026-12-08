# Final demo: 3–5 minutes

Optional spoken walkthrough. Recording and public hosting are not required.
Launch with `python run_demo.py`; open http://127.0.0.1:8000.

**0:00–0:35 — Question and comparison.**
“My project asks whether a graph model adapts to transaction-pattern changes better
than models using only local features. I compared XGBoost, an MLP and GraphSAGE
under four adaptation policies. This screen summarizes three seeds. These are
real Elliptic results; changing controls replays saved predictions.”
Show recency AP .4053/.1303/.1077. “AP measures ranking, not accuracy. XGBoost is
strongest here. I do not claim graphs can never help.”

**0:35–1:35 — Inspect decisions.**
Choose XGBoost/recency/seed 0/step 49/budget 10. Show 476 labeled transactions,
56 illicit, AP about .9360. “The threshold and review budget are different rules.
The fixed threshold flags 42 transactions, including 39 observed illicit. The
10% queue has 48 transactions and includes 44 observed illicit.” Change budget
to 5, show queue change and download CSV. “I am changing review capacity, not
training or choosing a new model threshold from test labels.” Restore 10.

**1:35–2:10 — Show the difficult period.**
Choose step 45, point to low-support warning and the temporal curve. “Some
post-shift snapshots have very few known illicit cases, so individual metrics are
unstable. No combination satisfies our sustained-recovery rule by the end of the
data. A strong final snapshot does not erase earlier failures.”

**2:10–3:00 — Real inference.**
Choose Predict from features, click **Run verified example now**. Show score
approximately .020136 and threshold .70. Expand Advanced to show 93 values.
“This is actual inference using the frozen XGBoost checkpoint, rather than replay.
The example is one real observed-licit case. A below-threshold score does not prove
legitimacy.” Download the example CSV, upload it, predict, compare scores and
save predictions. “Named-column validation prevents accidental feature-order errors.”

**3:00–3:40 — Graph and responsible use.**
Show the connections explanation. “GraphSAGE averages incoming-neighbor features
across two layers. It does not receive neighbor labels. My ranking and threshold
diagnostics both show weaknesses under shift; the graph does not win. Connections
alone are not proof of wrongdoing, so this tool supports human review and never
automatic sanctions. Labels reflect what investigators detected.”

**3:40–4:10 — Contribution and limitations.**
“The contribution is the model-by-adaptation study with a delayed-label protocol,
recovery rule, reproducible audits and an interactive review tool. Recency helps
the evaluated tree model most consistently. Next I would test longer real label
delays and graph ablations on new periods. This benchmark does not establish
production readiness.”

## Optional local walkthrough

Recording and public hosting are not required for the current submission.
Use this script only if a spoken walkthrough is useful. For routine verification,
follow LOCAL_INTERFACE_CHECKLIST.md and capture genuine screenshots when needed.

## Evidence to capture during the run

- Final one-click result and example CSV score agreement.
- Explorer at step 49, then changed review budget and CSV export.
- Low-support warning at step 45.
- An invalid input followed by a successful correction.

Record what actually happened. Do not report task success rates or task-time
improvements without participants and a defined evaluation procedure.

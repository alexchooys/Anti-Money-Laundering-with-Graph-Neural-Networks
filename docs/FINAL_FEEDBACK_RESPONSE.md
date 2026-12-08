# Peer feedback response and evidence boundary

| Feedback | Response | Evidence / remaining work |
|---|---|---|
| Manual 93-feature entry is difficult | Final UI adds one-click verified-example inference and folds raw values into Advanced. CSV and example loading from D3 remain. | API inference and stored-score parity pass. A final local browser check remains useful; old captures are labeled D3. |
| Explain graph-model underperformance | Final stored-score analysis separates threshold errors, AP ranking and per-snapshot budget capture. Architecture explains incoming aggregation and scope of two layers. | `results/final/`, PR and review-budget figures. Mechanisms such as harmful averaging remain hypotheses; no causal edge ablation was run. |
| More graph diagnostics | Retain executed D3 incoming-degree strata; report small illicit counts and differing prevalence. | 216 rows recomputed; 14/15 illicit cases in connected strata restrict conclusions. No neighbor-label features. |
| Innocent people connected to suspicious transactions | UI and final responsible-AI section explicitly explain association risk and forbid automatic sanctions. | Conceptual two-hop diagram and clear distinction between edges, observed labels and model decisions. No completed multi-hop laundering detector is claimed. |
| Simpler README / less ZIP workflow | README begins with clone, install, launch and an immediate real-output task; separate audit and full-training paths. | Eight backend test methods retained; `run_demo.py` launches locally. Existing executed Colab notebooks remain the full-training reference. |
| Report should be a final research product | New report synthesizes methods and results, verified primary literature, business implications, limitations and future work. | No claim of new training, predictive improvement, independent users or public deployment from documentation edits. |

The final additions analyze existing holdout predictions. They do not select new
thresholds, tune models on test labels, create independent test data or establish
universal architecture superiority. A recording and public demonstration link are outside the current submission
scope; a local interaction checklist is included.

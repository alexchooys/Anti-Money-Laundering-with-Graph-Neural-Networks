# Local interface check — no recording required

1. From the repository root: `python -m pip install -r requirements.txt`.
2. Launch: `python run_demo.py`; open http://127.0.0.1:8000.
3. Predict from features → Run verified example now. Expected score approximately
   0.020136, threshold 0.70, below review threshold. This is live frozen-XGBoost
   inference, not replay and not proof that a transaction is legitimate.
4. Download the example CSV, upload it and predict. Confirm the same score.
   Remove a required column and confirm a clear error, then restore the valid CSV.
5. Explorer: XGBoost / recency / seed 0 / step 49 / budget 10. Expect 476 known
   transactions, 56 illicit, queue 48, with 44 observed illicit in that queue.
6. Change budget to 5. Confirm the queue changes while the fixed threshold remains
   0.70. Export the queue and verify it matches the selected controls.
7. Select step 45 and confirm the low-support warning is visible.
8. If updating screenshots, capture the actual final input/result and explorer.
   Do not relabel the historical D3 screenshots as new final-interface captures.

Backend checks: `python -m unittest discover -s tests -v`.
Saved-score diagnostics: `python -m src.final_analysis`.
Optional Node logic check: `node tests/ui_flow_smoke.cjs`.
These checks do not rerun the CUDA training study or establish independent-user
usability. No additional model training is needed to apply the prepared UI and
analysis updates.

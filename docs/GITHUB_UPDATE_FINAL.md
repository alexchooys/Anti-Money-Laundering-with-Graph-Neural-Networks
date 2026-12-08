# Update the GitHub repository

The prepared package contains the updated project files. It has not been pushed
to GitHub from this workspace. Keep your existing .git directory and remote.

1. Clone your repository if it is not already on your computer:
   `git clone https://github.com/alexchooys/Anti-Money-Laundering-with-Graph-Neural-Networks.git`
2. Copy the contents of the prepared `aml-gnn/` folder into that local repository,
   replacing matching project files. Keep `.git/` and your untracked original data.
   Do not upload only a ZIP: GitHub should show the actual folders and files.
3. Review `git status` and `git diff --stat`. Confirm no credentials, raw source
   CSVs, virtual environments, or private banking information are staged.
4. Verify from the repository root:
   `python -m unittest discover -s tests -v`
   `python -m src.final_analysis`
   `python run_demo.py`
5. Optionally with Node installed:
   `node tests/ui_flow_smoke.cjs`
6. Stage the updated files:
   `git add README.md requirements.txt run_demo.py src ui tests notebooks results docs`
7. Commit and push:
   `git commit -m "Finalize temporal adaptation study, diagnostics and demo workflow"`
   `git push`
8. Open the repository on GitHub and verify that README, source folders, results,
   notebook and final report appear correctly. Recording is not required.

Key additions: `src/final_analysis.py`, `run_demo.py`,
`notebooks/Final_Study_Verification.ipynb`, `results/final/`,
`docs/figures_final/`, final-report sources/PDF and the local interaction checklist.
Key updates: README, UI and requirements commentary; no new package is required
by the final diagnostics. All original baselines remain available.

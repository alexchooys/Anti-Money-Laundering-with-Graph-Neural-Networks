# Compile the final report

The supplied PDF is a 12-page local IEEE-style rendering with 10-point
Times-compatible body type, two columns, 19 mm top/bottom and 20 mm left/right
margins, and a 10 mm column gap. It includes references within the page limit.
It is not an output of the official IEEEtran class: that class and Microsoft's
Times New Roman font are not installed in the local rendering setup.
Do not claim exact Times New Roman font embedding for this PDF.

For the official template, open
https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn
or use the IEEE author templates page:
https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/ .
Upload the source bundle's files into that project and set
**Final_Report_IEEEtran.tex** as Main document. Compile twice using pdfLaTeX.
The assignment-specific margins and gap are explicitly set in that entry file.
The class uses its standard Times family. If your instructor requires the exact
Microsoft Times New Roman face, use a licensed local font installation and an
appropriate Unicode-LaTeX font setup, then inspect the embedded PDF fonts.

The shared text is `Final_Report_Body.tex`, and numbered bibliography entries
are in `Final_References.tex`. Figures are already included in `figures_final/`,
`figures_d3/` and `interface_v2/`. `Final_Report_Local.tex` reproduces the supplied
layout in a normal TeX installation with these packages. No invented IEEEtran
class is bundled. Main_IEEEtran.tex in the full repository is the archived D3
entry; use the explicitly named Final_Report_IEEEtran.tex for this submission.

Before submitting:

1. Check the local interface with `LOCAL_INTERFACE_CHECKLIST.md`; no recording or
   public link is required for this submission.
2. Compile the official-class source, check the 10–12 page limit, references and
   all figures, and download the resulting PDF. Template changes can alter pagination.
3. Check author name **Yuanseng Choo** and source repository visibility.
4. Retained D3 captures are historical evidence. Use actual new screenshots if
   illustrating the final one-click interface.

#!/bin/bash
# Compile main.tex to main.pdf.  On Quest pdflatex is not on the default PATH, so TeX Live 2020 is added when present.
cd "$(dirname "$0")"
T=$(ls -d /software/texlive/2020/bin/*/ 2>/dev/null | head -1); [ -n "$T" ] && export PATH="$T:$PATH"
pdflatex -interaction=nonstopmode main >/dev/null; bibtex main | tail -2
pdflatex -interaction=nonstopmode main >/dev/null; pdflatex -interaction=nonstopmode main | tail -2
if grep -nE '^!|undefined' main.log; then echo "PROBLEMS ABOVE"; exit 1; else echo "main.pdf built with no errors or undefined references"; fi

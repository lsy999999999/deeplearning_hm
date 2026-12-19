@echo off
rem Build the Chinese LaTeX report with XeLaTeX (Windows, TeX Live/MiKTeX).
cd /d "%~dp0"
xelatex -interaction=nonstopmode -halt-on-error main.tex || exit /b 1
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex || exit /b 1
xelatex -interaction=nonstopmode -halt-on-error main.tex || exit /b 1
echo.
echo Built: %~dp0main.pdf

XELATEX ?= xelatex
BIBTEX  ?= bibtex
LATEXFLAGS ?= -interaction=nonstopmode -halt-on-error

MAIN = main

.PHONY: all clean view

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex references.bib $(wildcard sections/*.tex) $(wildcard figures/*.tex)
	$(XELATEX) $(LATEXFLAGS) $(MAIN).tex
	$(BIBTEX) $(MAIN)
	$(XELATEX) $(LATEXFLAGS) $(MAIN).tex
	$(XELATEX) $(LATEXFLAGS) $(MAIN).tex

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).toc $(MAIN).pdf

view: $(MAIN).pdf
	@echo "Open $(MAIN).pdf with your PDF viewer."

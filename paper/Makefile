# Makefile for the dualcoll preprint paper
LATEX    := pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX   := bibtex
SECTIONS := $(wildcard sections/*.tex)

.PHONY: all clean

all: main.pdf

main.pdf: main.tex $(SECTIONS) refs.bib
	$(LATEX) main
	$(BIBTEX) main
	$(LATEX) main
	$(LATEX) main

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.pdf

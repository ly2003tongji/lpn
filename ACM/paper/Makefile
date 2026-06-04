PDF=pdflatex
BIB=bibtex
MAIN=paper

.PHONY: all clean

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex $(MAIN).bib acmart.cls ACM-Reference-Format.bst
	$(PDF) -interaction=nonstopmode $(MAIN).tex
	$(BIB) $(MAIN)
	$(PDF) -interaction=nonstopmode $(MAIN).tex
	$(PDF) -interaction=nonstopmode $(MAIN).tex

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).pdf

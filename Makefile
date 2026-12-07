# Build the book from the repository root.
#   make            build main.pdf
#   make clean      remove LaTeX auxiliary files
#   make release    build and copy the PDF into releases/

LATEXMK = latexmk -pdf -interaction=nonstopmode -file-line-error

.PHONY: all clean release

all:
	$(LATEXMK) main.tex

clean:
	latexmk -C
	rm -f main.bbl main.run.xml main.synctex.gz

release: all
	mkdir -p releases
	cp main.pdf releases/Digital_Communication_Volume_4.pdf

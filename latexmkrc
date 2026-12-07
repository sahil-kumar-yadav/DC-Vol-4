# latexmk configuration (used by `make` and by Overleaf).
$pdf_mode = 1;          # build with pdfLaTeX
$bibtex_use = 1.5;      # run BibTeX when a .bib is used; keep .bbl on cleanup
$pdflatex = 'pdflatex -interaction=nonstopmode -file-line-error %O %S';

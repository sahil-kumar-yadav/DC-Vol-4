# Digital Communication: From First Principles to 6G
## Volume 4 -- Digital Communication: From Baseband to Detection

One Overleaf/LaTeX project. It assumes Volumes 2 and 3 (mathematics and physics for
communication engineers; signals and systems) and teaches the digital link from the
source to the detector, so a chemical engineer can follow it.

**Status:** Volume 4: Batches 1-7 (Chapters 1-44) and the end-of-volume project drafted. See [`docs/Outline.md`](docs/Outline.md).

## Build

- **Overleaf:** import this repository. The main document is `main.tex`
  (compiler: pdfLaTeX). `latexmkrc` is picked up automatically.
- **Locally:** `make` (or `latexmk -pdf main.tex`). `make clean` removes
  auxiliary files; `make release` copies the PDF to `releases/`.

## Layout

```
main.tex                 master file (title page, front matter, chapters, references)
preamble.tex             packages, typography, teaching boxes, notation macros
frontmatter/             titlepage.tex, preface.tex, notation.tex (notation register),
                         vol2labels.tex and vol3labels.tex (generated cross-volume numbers)
chapters/chapters.tex    the chapter list (\part line before the first chapter of each part)
chapters/chNN.tex        one file per chapter
code/                    Python labs used by the chapters (standard library only)
figures/                 images (diagrams are drawn in TikZ/pgfplots inside the chapters)
references/references.bib   BibTeX database
templates/chapter_template.tex   skeleton for a new chapter
tools/new_chapter.py     creates a chapter from the template
tools/vol2labels.py, tools/vol3labels.py   regenerate the cross-volume label files
docs/                    Outline.md (chapter status) and Writing_Standards.md
```

Volumes 2 and 3 live in their own repositories.

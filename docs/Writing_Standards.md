# Writing Standards

Rules for every chapter.

## 1. Before writing a chapter
Decide what the reader must be able to do at the end (explain, derive, compute,
implement). Write these as the learning objectives first. Do not write a chapter
only because it appears in the syllabus.

## 2. Chapter structure
Use `templates/chapter_template.tex` (or `tools/new_chapter.py`). Order:
prerequisites, learning objectives, motivation, intuition, definitions,
mathematical development, worked examples with sanity checks, engineering
context, takeaways, exercises, answers to selected exercises, further reading.

## 3. Content rules
| Standard | Requirement |
|----------|-------------|
| Prerequisites | State what the reader must already know. |
| Definitions | Define each term in one line before it is used. |
| Notation | One meaning per symbol throughout the book; register it in `frontmatter/notation.tex` and `preamble.tex`. |
| Equations | Derive important formulas step by step, justifying each step. |
| Units | Explain every physical quantity and its unit; use `siunitx`. |
| Examples | Include a conceptual and a numerical example; verify numbers by running them. |
| Sanity checks | Give a limiting case or a second method, and say whether it agreed. |
| Diagrams | Draw in TikZ or pgfplots (or save under `figures/`). |
| Applications | Connect each idea to a real system. |
| References | Cite original papers, IEEE publications, 3GPP specifications and ITU recommendations; add entries to `references/references.bib`. |
| Exercises | Increasing difficulty; answers to a selection at the chapter end. |
| Code | Short, runnable listings in `code/`, included with `\lstinputlisting{code/...}`. |

## 4. Technical currency (standards and emerging technology)
Every statement about a standard, release or emerging technology is dated and
cited, and is labelled with exactly one maturity level:
commercially deployed, published standard, under standardisation,
experimentally demonstrated, or research proposal. Use the `techstatus` box.
Re-check these statements before the volume is finalised.

## 5. Style
Simple language, British spelling, no filler, all mathematics in LaTeX, do not
skip algebra. A chemical-engineering analogy is welcome when it helps, always
with a note on where the analogy fails.

## 6. Checklist before a chapter is marked "Reviewed"
- [ ] Learning objectives are all covered and testable by the exercises
- [ ] Every new term defined before use
- [ ] Every derivation shows all steps; numbers verified
- [ ] Cross-references and citations resolve (no `??` in the PDF)
- [ ] No overfull boxes or figures running into the margin
- [ ] Dated claims about standards re-checked against the source

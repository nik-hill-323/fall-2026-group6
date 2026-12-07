## Instruction for research paper

- For your capstone project you need to write a research paper.
- If you are submitting to any journal and conference you need to use their templates.
- 

## Target venue: IJCNN 2027

The paper is submitted to **IJCNN 2027**, the International Joint Conference on Neural Networks of the IEEE
Computational Intelligence Society and the International Neural Network Society (INNS), Cape Town, South Africa,
June 14 to 18, 2027. Call for papers: https://ijcnn.org/2027/authors/call-for-papers

| Date (from the call for papers) | |
|---|---|
| December 1, 2026 | Paper submissions open (the conference FAQ still says "TBD": check on the day) |
| January 31, 2027 | Regular paper deadline (time zone not stated yet) |
| March 15, 2027 | Acceptance notification |
| April 12, 2027 | Camera ready |
| June 14 to 18, 2027 | Conference |

**Format:** complete papers of no more than six (6) pages in the IEEE two-column conference proceedings format.

**Template:** the IEEE conference template, IEEEtran in conference mode (`\documentclass[conference]{IEEEtran}`),
from https://www.ieee.org/conferences/publishing/templates.html.

## Two versions of the paper

| Version | Folder | Format | Pages |
|---|---|---|---|
| Course paper | [`Latex/`](Latex/): `Paper_Temp.tex`, `Paper_Temp.pdf` | IEEEtran journal mode, with authors | 15 |
| IJCNN 2027 version | [`IJCNN/`](IJCNN/): `ijcnn2027.tex`, `ijcnn2027.pdf` | IEEEtran conference mode, anonymous for double blind review | 6 |

The IJCNN version is cut from the course paper. Every number in it comes from the course paper or from the result
files that paper cites, so a number is changed there first. `IJCNN/` builds on its own (`latexmk -pdf ijcnn2027.tex`)
with its own copy of `references.bib` and, in `IJCNN/Fig/`, a copy of the one figure it uses. To stay within 6 pages
it has one of the six algorithms (the H1 analysis) and no H1 heat maps; the course paper has all of them.

**Course milestone:** the submission confirmation e-mail is due on December 8, 2026 (Final Presentation + Journal
Submission), so the paper is submitted in the first week of the window, December 1 to 8.

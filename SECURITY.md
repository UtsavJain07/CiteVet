# Security policy

## Reporting a vulnerability

Please report security problems privately: on the repository's **Security** tab, choose
**Report a vulnerability**. Don't open a public issue for them. A report that says what is affected
(the command line, the GitHub Action, the pre-commit hook or the web demo), how to reproduce it and
what it allows is the most useful.

Fixes go into the latest release only.

## What CiteVet treats as untrusted

Every input file (`.bib`, `.tex` and the files it includes, PDFs, pasted lists) and every answer from a
scholarly database or a language model. In short:

- LaTeX includes are read only when they are TeX files inside the document's folder and outside
  hidden folders; sizes, nesting and macro expansion are capped.
- PDFs are read in a separate process with a time limit, and memory and CPU limits where the
  operating system enforces them (Linux does).
- `citevet fix` writes through temporary files and never through a symbolic link at the backup's
  path.
- A claim-check verdict other than "can't tell" must quote the cited abstract verbatim, so text
  planted in a document or an abstract can't make up its evidence.
- The GitHub Action hands its inputs to the shell only through environment variables, and the
  annotations it prints are escaped.
- The web demo never stores uploads (a PDF touches a private temporary folder only while it is
  read), deletes results after an hour, and limits sizes, rates and concurrency;
  [docs/deploy.md](docs/deploy.md) lists its protections.

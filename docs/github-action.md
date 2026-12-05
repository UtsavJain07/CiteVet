# Checking references in pull requests and before each commit

CiteVet can check a bibliography wherever it changes: as a GitHub Action that annotates the
entries that need fixing, right next to their lines in a pull request, and as a
[pre-commit](https://pre-commit.com) hook.

## The GitHub Action

### Basic use

```yaml
# .github/workflows/references.yml
name: References

on:
  pull_request:
  push:
    branches: [main]

permissions:
  contents: read

jobs:
  citevet:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: UtsavJain07/CiteVet@v0.5.0
```

This checks every `.bib` file in the repository. The step fails when an entry is not found or
has a major mismatch (wrong authors, year, venue or DOI); every entry worth a look gets an
annotation, and the whole report goes to the job summary. Pin a release tag, or a commit SHA if
you prefer: CiteVet is installed from the action's own checkout, so the command and the action
always come from the same version.

### Only when a bibliography changes

```yaml
on:
  pull_request:
    paths: ["**.bib"]
```

### Choosing what fails the check

`fail-on` takes any verdicts and flags, like `citevet check --fail-on`:

```yaml
      - uses: UtsavJain07/CiteVet@v0.5.0
        with:
          files: paper/references.bib
          fail-on: not_found,mismatch,retracted
```

`fail-on: none` never fails the step; the annotations and the summary are still there.

### With a contact address for Crossref

Crossref serves requests that carry a contact address from a faster pool. Keep the address out
of the workflow file with a secret (or a variable):

```yaml
      - uses: UtsavJain07/CiteVet@v0.5.0
        with:
          email: ${{ secrets.CROSSREF_CONTACT_EMAIL }}
```

Workflows triggered by pull requests from forks get no secrets; the check then runs without the
address, only more slowly. CiteVet never prints the address.

### Inputs

| Input | Default | Meaning |
|---|---|---|
| `files` | `**/*.bib` | Files to check: glob patterns separated by spaces or new lines, relative to the working directory, where `**` matches any number of folders. Files under `node_modules` and `.git` are skipped. A name without wildcards that matches no file fails the step. |
| `fail-on` | `not_found,mismatch` | Comma-separated verdicts and flags that fail the step (`verified`, `mismatch`, `not_found`, `cant_check`, `incomplete`, `retracted`, `duplicate`, `published_version`, `doi_suggested`), or `none`. |
| `sources` | all | Comma-separated sources to consult, as for `--sources`. |
| `email` | none | Contact address sent to Crossref. |
| `cache` | `true` | Keep the response cache between runs (see [Caching](#caching)). |
| `args` | none | Extra arguments for `citevet check`, separated by spaces, such as `--concurrency 2 --only-problems`. Values cannot contain spaces. |

### Outputs

| Output | Meaning |
|---|---|
| `checked` | References checked, over all files. |
| `problems` | Entries that matched `fail-on`, over all files. |

The outputs are set even when the step fails, so a later step can use them:

```yaml
      - uses: UtsavJain07/CiteVet@v0.5.0
        id: citevet
        continue-on-error: true
      - name: Report
        env:
          PROBLEMS: ${{ steps.citevet.outputs.problems }}
          CHECKED: ${{ steps.citevet.outputs.checked }}
        run: echo "${PROBLEMS} of ${CHECKED} references need fixing"
```

The step's exit status is the worst of the files it checked: 1 when an entry matched `fail-on`,
2 when a file could not be checked (unreadable, or no scholarly source reachable).

### What the annotations look like

Each entry that needs a look gets one annotation on its lines:

| Level | When |
|---|---|
| error | The entry matches `fail-on`. |
| warning | Any other entry a person should look at: not found, incomplete, a major issue, retracted or listed twice. |
| notice | A suggestion only: a DOI to add, or the published version of a cited preprint. |

A notice with the totals comes first. For `examples/sample.bib`, the action prints, among others:

```
::notice title=CiteVet%3A examples/sample.bib::11 references checked: 3 mismatches · 1 not found · 1 can't check · 6 verified; flags: 1 retracted · 1 duplicate · 3 DOIs to add; 4 entries matched --fail-on mismatch,not_found
::error file=examples/sample.bib,line=80,endLine=86,title=CiteVet%3A Mismatch::jumper2021alphafold: Matches Crossref 10.1038/s41586-021-03819-2, but DOI 10.1038/s41586-021-03819-9 is not registered%0AEvidence: https://doi.org/10.1038/s41586-021-03819-2
::warning file=examples/sample.bib,line=46,endLine=56,title=CiteVet%3A Verified (retracted)::wakefield1998ileal: Matches Crossref 10.1016/s0140-6736(97)11096-0%0ARetracted%0AEvidence: https://doi.org/10.1016/s0140-6736(97)11096-0
```

In the pull request's **Files changed** tab, the first annotation appears under lines 80 to 86
of `examples/sample.bib`, titled **CiteVet: Mismatch**, with the summary, the major issues the
summary does not state, any flags, and a link to the record the entry was matched to.

The job summary of the run holds the full Markdown report for each file: the entries that need
attention in one table, then the verified entries folded away.

GitHub shows at most 10 errors, 10 warnings and 10 notices per step, and 50 annotations per
job. Errors therefore come first, then warnings, then notices, each with the most serious
problems first. Every annotation is still in the step's log, every entry is in the summary,
and the summary says when some annotations were not shown. Entries without a line number
(references read from a PDF) get no annotation and appear in the summary only.

### Caching

CiteVet caches the answers of the scholarly APIs in `~/.cache/citevet`. With `cache: true` the
action restores that folder at the start of a run and saves it at the end, also when the check
failed (that is when it runs again soon). The key is the hash of the repository's `.bib` files,
and a run after an edit starts from the most recent earlier cache, so only new or changed
entries cause requests. Each answer still expires after the time CiteVet allows for its source.

### Security

The action needs no permissions beyond reading the repository (`contents: read`) and no
secrets. Inputs reach its scripts as environment variables and are never run as code. Text
from the checked files and from the scholarly records is escaped before it is printed, so a
crafted title cannot issue workflow commands, and the messages CiteVet writes to standard error
are shown between `stop-commands` markers for the same reason.

### Running the command yourself

`--format github` is a regular output format: the annotations go to standard output, and when
the variables GitHub sets are there, the Markdown report is appended to the job summary
(`$GITHUB_STEP_SUMMARY`) and the step outputs `checked` and `problems` are set
(`$GITHUB_OUTPUT`). Files are named relative to `$GITHUB_WORKSPACE`, so annotations land on the
right file wherever the command runs from.

```yaml
      - uses: astral-sh/setup-uv@v10.4.2
      - run: uvx --from git+https://github.com/UtsavJain07/CiteVet@v0.5.0 citevet check refs.bib --format github
```

## The pre-commit hook

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/UtsavJain07/CiteVet
    rev: v0.5.0
    hooks:
      - id: citevet
```

The hook runs on staged `.bib` files and prints the same report as `citevet check --quiet`
when one of them has an entry that matches `--fail-on`. Each file gets its own run. Arguments
go to every run, so options work as on the command line (an argument that names an existing
file is checked as a file):

```yaml
      - id: citevet
        args: [--fail-on, not_found]
```

The check needs the network. Without it, or when no source answers, it stops with exit status
2 and blocks the commit; `SKIP=citevet git commit ...` commits without it. Answers are cached in
`~/.cache/citevet`, so unchanged entries are quick to check again. To check before each push
instead of each commit, add `stages: [pre-push]` to the hook.

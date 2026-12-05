# Deploying the web demo

The demo is one free [Render](https://render.com) web service running the image
`ghcr.io/utsavjain07/citevet`. Pushing a version tag starts the pipeline:

```
tag v1.2.3 ──► Release: lint, types, tests ──► build the linux/amd64 image ──► start it once
                 ──► push ghcr.io/utsavjain07/citevet:1.2.3, :1.2, :latest + provenance attestation
           ──► Deploy: Render deploy hook with imgURL=…:1.2.3 ──► live
```

Render keeps the running version until the new one answers its health check, so a broken image
never replaces a working one.

## One-time setup

1. **Publish a first image.** Set `version` in `pyproject.toml`, then tag that commit and push
   the tag:

   ```bash
   git tag v1.2.3
   git push origin v1.2.3
   ```

   The Release workflow fails if the tag and the version differ. The Deploy workflow skips with
   a notice until step 4.

2. **Let Render pull the image.** A new GHCR package is private. Either:
   - make it public (recommended): open the
     [package settings](https://github.com/users/UtsavJain07/packages/container/citevet/settings),
     then under **Danger Zone** choose **Change visibility** and **Public**. This cannot be
     undone; or
   - keep it private: create a classic personal access token with only the `read:packages`
     scope ([create one](https://github.com/settings/tokens/new?scopes=read:packages)), then in
     Render open **Workspace Settings**, **Container Registry Credentials**, **Add credential**:
     name `ghcr`, registry GitHub, username `UtsavJain07`, the token. Choose that credential in
     step 3 (with the Blueprint, uncomment `creds` in `render.yaml`).

3. **Create the web service.** In the Render Dashboard: **+ New**, **Web Service**,
   **Existing Image**.
   - Image URL: `ghcr.io/utsavjain07/citevet:latest`, then **Connect**.
   - Name: `citevet` (the address becomes `https://citevet.onrender.com`, or a variant if the
     name is taken).
   - Region: **Virginia (US East)**, close to Crossref, OpenAlex, arXiv and doi.org. It cannot be
     changed later.
   - Instance type: **Free**.
   - **Advanced**, Health Check Path: `/healthz`.
   - Environment variables: see [below](#environment-variables). Leave `PORT` alone: Render sets
     it and the image listens on it.
   - **Deploy**.

   Alternatively, **+ New**, **Blueprint** and pick this repository: `render.yaml` describes the
   same service and asks for the variables.

4. **Connect the deploy hook.** In the service's **Settings**, section **Deploy**, copy the
   **Deploy Hook** URL. It is a secret: anyone holding it can redeploy the service. On GitHub,
   open the repository's **Settings**, **Secrets and variables**, **Actions**, **New repository
   secret**, name it `RENDER_DEPLOY_HOOK_URL` and paste the URL. From now on every version tag
   deploys itself.

5. **Check it.** Open the service's address; `/healthz` answers `200`. Then check how visitors'
   addresses reach the app, since the per-address limits depend on it:

   1. Open the start page once in a normal browser (one that adds no `X-Forwarded-For` header
      of its own). In the service's **Logs**, find the line the app writes once per start:

      ```
      INFO citevet.web.app: X-Forwarded-For on the first request had 1 entry; CITEVET_WEB_TRUSTED_PROXIES is 1; CF-Connecting-IP was not set
      ```

      No address is logged, only how many entries the header had: each is the address a proxy
      in front of the app received the request from.
   2. If the number of entries differs from `CITEVET_WEB_TRUSTED_PROXIES`, set the variable to
      that number in the service's **Environment** page (or in `render.yaml`) and let Render
      redeploy. Never set it higher than the logged count: the app would then read an entry the
      visitor wrote, and anyone could pick the address they are counted as. Set too low, many
      visitors share one address. If `CF-Connecting-IP was set`, Cloudflare sits in front of
      Render's proxy; expect two entries, and so `CITEVET_WEB_TRUSTED_PROXIES=2`.
   3. Requests whose header has fewer entries than expected all count against one shared
      address. If even a phone on mobile data is told that "a check from your address is already
      waiting or running" while you run one, that is what is happening: look at the log line
      again.

   Then start a check and, while it runs, start another from the same network: it is refused,
   while a device on another network (a phone on mobile data) can still start one.

## Environment variables

Set these in the service's **Environment** page. All are optional.

| Variable | Effect |
|---|---|
| `CONTACT_EMAIL` | Sent to Crossref as a contact address; unlocks its faster pool. Recommended. |
| `GROQ_API_KEY` | Offers the language-model option on the upload page (unticked by default). The reference strings of checks that use it are sent to Groq. |
| `OPENALEX_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY` | Higher quotas. Without a key OpenAlex allows about 100 title searches a day per address, and Render's outgoing addresses are shared. |
| `CITEVET_WEB_TRUSTED_PROXIES` | Proxies in front of the app that append to `X-Forwarded-For`; `1` on Render (see step 5 above for how to check it). |
| `CITEVET_WEB_*` | Other limits and timings, named after the fields in `src/citevet/web/settings.py`, e.g. `CITEVET_WEB_JOBS_PER_DAY=300`. Among them: `CITEVET_WEB_PDF_MEMORY_LIMIT` and `CITEVET_WEB_PARSE_MEMORY_LIMIT` (bytes of address space for the processes that read a PDF's text and an input's references; 256 MB each), `CITEVET_WEB_MAX_UPLOADS` (2 submissions arriving at once, one per address) and `CITEVET_WEB_UPLOAD_TIMEOUT` (60 seconds for a submission to arrive). |

## What the demo stores

- **Uploads:** read in memory and passed to the process that reads their references through a
  pipe. A PDF is written to a temporary file that is deleted as soon as its references have been
  read, and the uploaded bytes are dropped once the references are extracted.
- **Checks and their results:** in memory, deleted one hour after the check finishes
  (`CITEVET_WEB_RESULT_TTL`).
- **Visitor addresses:** only as counters for the per-address limits (IPv6 per /56 network), in
  memory, forgotten 24 hours after an address's last check. The container writes no access log;
  the app's own log notes when checks start and finish, by the first characters of their id.
- **A cookie:** starting a check sets `citevet_check` (HttpOnly, SameSite=Strict, Secure over
  HTTPS) to that check's id for a day, so that a second submission from the same browser can be
  pointed to the first. Nobody else at the address is shown the link.
- **Lookup cache:** the answers of the scholarly APIs: the request URLs, which contain titles and
  author names from the checked references, and the public records returned. It lives at
  `CITEVET_CACHE_PATH` (`/tmp/citevet/http-cache.sqlite3`) on the instance's temporary disk, and
  every minute the app deletes the rows that are as old as the results it keeps (overwriting
  them in the file), so nothing stays longer than an hour.
- **Language-model answers,** for checks with the language model: in a folder of the app's own
  process under `/tmp` (readable by that process only), each kept for at most an hour, the folder
  deleted when the app stops. The daily request counts sit next to the lookup cache; they hold no
  references.

Reports never say which answers came from the cache (no `cached` marks, timings or cache counts),
so a report cannot tell one visitor what another checked; only how quickly a check finishes still
hints at it, for the hour at most that an answer stays cached. Nothing else is kept: no database,
no accounts. Every restart, redeploy or spin-down wipes memory and the temporary disk alike.

## Protections in front of the app

uvicorn is started with `--no-proxy-headers`, so it hands the app the address of the connection
as it is; the app reads `X-Forwarded-For` and `X-Forwarded-Proto` itself, believing only the
entries the trusted proxies wrote. `--limit-concurrency 64` answers `503` once 64 connections
are open. Within the app, each address may send one submission at a time (two may arrive at
once), each submission must arrive within a minute, and each address may have one check waiting
or running and four live progress streams open. An input's references are read in a separate
process capped at 256 MB of address space and a minute (a PDF's text in another, with 256 MB and
90 seconds of its own), so a hostile file stops that process, never the server; BibTeX with more
than twice the 150 references a check covers is refused before it is read.

## Free-tier behaviour

- The service sleeps after 15 minutes without incoming requests. The next visit wakes it in about
  a minute while Render shows a loading page; checks in progress and results do not survive.
- 0.1 CPU and 512 MB: one check runs at a time and the others wait in a queue. The processes that
  read PDFs and reference lists are capped at 256 MB of address space each; raise
  `CITEVET_WEB_PDF_MEMORY_LIMIT` on a larger instance if large PDFs fail with "needs more memory
  than allowed".
- 750 instance hours a month per workspace; one service running all month uses about 744.
- 5 GB of outbound traffic a month, including the calls to the scholarly APIs. Going over
  suspends the free services until the next month, and Render may suspend a free service whose
  outbound traffic is unusually high. The per-address and daily limits bound it; if the
  service's **Metrics** page shows outbound bandwidth climbing, lower `CITEVET_WEB_JOBS_PER_DAY`.

## Rolling back

On GitHub, open **Actions**, **Deploy**, **Run workflow**, enter an older tag such as `1.2.2`,
and run it. Any tag still in the registry works; Render's own **Rollback** button reaches only the
two previous deploys on the free plan. To return to the newest version, run it again with the
newest tag, or use Render's **Manual Deploy**, **Deploy latest reference** (which pulls `:latest`).

Running **Release** by hand on a tag rebuilds that version (for example to pick up base-image
fixes) and pushes only its exact tag; it is not deployed automatically.

## Running the image locally

```bash
make docker                                  # builds citevet:dev for linux/amd64
docker run --rm -p 8000:8000 -e CITEVET_WEB_TRUSTED_PROXIES=0 citevet:dev
                                             # then open http://localhost:8000
```

With no proxy in front, `CITEVET_WEB_TRUSTED_PROXIES=0` tells visitors apart by the address of
their connection; left at `1`, every request lacks the proxy's `X-Forwarded-For` entry and all
of them share one address (one check at a time for everybody). Or run a published version:
`docker run --rm -p 8000:8000 -e CITEVET_WEB_TRUSTED_PROXIES=0 ghcr.io/utsavjain07/citevet:latest`.
Pass settings with `-e`, for example `-e CONTACT_EMAIL=you@example.org -e GROQ_API_KEY` (a name
without a value passes the value from your shell).

On Apple silicon the amd64 image runs under emulation, and the emulator's own memory counts
towards the 256 MB of address space the reading processes may use, so every check fails with
"Something went wrong on our side". Raise both caps for such a run
(`-e CITEVET_WEB_PARSE_MEMORY_LIMIT=4294967296 -e CITEVET_WEB_PDF_MEMORY_LIMIT=4294967296`), or
build a native image for local use with `docker build -t citevet:dev .`, where the defaults
work as on Render.

To check an image's provenance:

```bash
gh attestation verify oci://ghcr.io/utsavjain07/citevet:1.2.3 --owner UtsavJain07
```

## Troubleshooting

- **Every check fails while reading the input.** The child processes that read files are capped at
  256 MB of address space each. If the instance's runtime needs more (emulated platforms do), raise
  `CITEVET_WEB_PDF_MEMORY_LIMIT` and `CITEVET_WEB_PARSE_MEMORY_LIMIT`, for example to `402653184`
  (384 MB), keeping their sum plus about 150 MB for the server under the instance's memory.
- **Every visitor shares one rate limit.** The proxy chain is shorter than `CITEVET_WEB_TRUSTED_PROXIES`
  expects; check the hop count logged at the first request and adjust the setting.

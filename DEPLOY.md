# Deploying the dashboard

There are two ways to run the dashboard outside your own Python environment:

| | Streamlit Community Cloud | Docker |
|---|---|---|
| Result | A public link such as `https://<name>.streamlit.app` | Runs on any computer or server |
| Data | The demo snapshot (`demo/`) committed to GitHub | Your own folders, or the demo snapshot |
| Cost | Free | Free locally; a host such as Render or Railway for a public link |

Both use the **demo snapshot**: a copy of your pipeline results in `demo/`. The raw Olist
data is not needed. When the dashboard starts without results, it copies the snapshot into
`logs/`, `datasets/processed/` and `knowledge_base/`, and the sidebar shows *demo snapshot*.

## 1. Make the demo snapshot

Run the pipeline (or at least have current results), then:

```
python scripts/make_demo_snapshot.py
```

It lists what it packed and skips any file over GitHub's 100 MB limit. The dashboard
works without skipped files; only the feature that needs a file is switched off (for
example, looking up order IDs if the search index is skipped).

## 2a. Streamlit Community Cloud (public link)

1. Commit and push the snapshot:
   ```
   git add demo Dockerfile docker-compose.yml .dockerignore DEPLOY.md
   git commit -m "Add demo snapshot and deployment files"
   git push
   ```
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose your repository and branch, and set
   **Main file path** to `frontend/app.py`.
4. Under **Advanced settings**, choose **Python 3.12**.
5. Click **Deploy**. The first build takes a few minutes while it installs the requirements.

When you update your results, run the snapshot script again and push; the app redeploys
automatically.

## 2b. Docker

Build the image (from the project folder):

```
docker build -t cross-domain-intelligence .
```

Run it with the demo snapshot:

```
docker run -p 8501:8501 cross-domain-intelligence
```

Or run it with your own data folders (live uploads and pipeline runs are kept on your disk):

```
docker compose up                      # dashboard on http://localhost:8501
docker compose run --rm pipeline       # full pipeline; raw Olist CSVs in datasets/raw/olist/
```

Open http://localhost:8501. The container has a health check at `/_stcore/health`.

### Public link with Docker (Render, Railway, Fly.io)

Push the repository (with `demo/`) to GitHub and create a new web service from it. The host
builds the `Dockerfile` and sets the `PORT` variable, which the image already uses.

## Notes

- A hosted copy is for showing the project. Datasets uploaded there are lost when the host
  restarts the app, unless the host provides a persistent disk.
- Do not commit API keys or `.env` files; they are ignored by `.gitignore` and `.dockerignore`.
- `requirements.txt` includes spaCy (used by the pipeline's NLP stage). The image downloads the
  spaCy model at build time; pass `--build-arg INSTALL_SPACY_MODEL=0` to skip it.

# Deploying the Skin-Lesion Research Dashboard

The app (`app.py`) runs CPU-only inference and ships with the trained checkpoint
(`outputs/runs/resnet18/best.pt`, ~43 MB) and bundled sample images
(`assets/samples/`), so **a deployment does not need the HAM10000 dataset**.

The dataset (`python -m src.download`) is only required for training/evaluation.

---

## Option A — Hugging Face Spaces (recommended, free)

1. Create a Space: <https://huggingface.co/new-space> → SDK **Gradio**, hardware **CPU basic (free)**, visibility your choice.
2. Add the following YAML front-matter to the **top of `README.md`** in the Space (Spaces read this; keep it above the existing title):

   ```yaml
   ---
   title: Skin Lesion Classifier
   emoji: 🩺
   colorFrom: blue
   colorTo: sky
   sdk: gradio
   app_file: app.py
   pinned: false
   ---
   ```

3. Push this repo to the Space:

   ```bash
   git remote add space https://huggingface.co/spaces/<your-user>/<your-space>
   git push space main
   ```
   (Use a Hugging Face **write token** as the password. The Space installs
   `requirements.txt` and runs `app.py` on port 7860 automatically.)

The app reads `GRADIO_SERVER_NAME`/`PORT` from the environment, so no code change
is needed.

---

## Option B — Render / Railway / Cloud Run (Docker, from GitHub)

A `Dockerfile` is included. On any Docker host:

```bash
docker build -t skin-lesion-classifier .
docker run -p 7860:7860 skin-lesion-classifier
# open http://localhost:7860
```

- **Render:** New → **Web Service** → connect the GitHub repo → Environment **Docker** → it detects the `Dockerfile`. Render sets `$PORT`; the app honours it.
- **Railway / Fly.io / Cloud Run:** deploy the Dockerfile; expose port `7860` (or set `PORT`).

Health check path: `/`.

---

## Option C — Instant temporary link (no deploy)

```bash
python app.py --share
```
Prints a public `*.gradio.live` URL (valid ~72 hours).

---

## Notes

- **GPU is not required** — ResNet-18 inference + Grad-CAM run fine on CPU (~1–2 s/image).
- `requirements.txt` prefers CPU torch wheels (`--extra-index-url .../whl/cpu`) to keep cloud builds small.
- The model is a **research prototype, not a medical device**.

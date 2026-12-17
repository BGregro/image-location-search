# Phone demo

A small web page: upload or take a photo, see the guessed location and the
other top guesses on a map. It calls `geolocate.locate()`, the same function
as the CLI, so model improvements show up here automatically.

## Run it on a computer

```bash
pip install -e . gradio
python demo/app.py          # then open http://localhost:7860
```

## Host it privately for free (Hugging Face Space)

The demo runs on a free Hugging Face Space (2 CPUs, 16 GB RAM). A **private**
Space is only visible to you while logged in to Hugging Face, so open it in
your phone's browser (or the Hugging Face app) while signed in.

One-time setup, all doable from a phone browser:

1. Create a free account at https://huggingface.co/join.
2. Create a token at https://huggingface.co/settings/tokens: type **Write**.
   Copy it (it is shown only once).
3. In this GitHub repo, open **Settings → Secrets and variables → Actions**:
   - **Secrets** tab → New repository secret: name `HF_TOKEN`, value = the token.
   - **Variables** tab → New repository variable: name `HF_SPACE`,
     value = `<your-hf-username>/where-was-this`.
4. Open **Actions → deploy demo → Run workflow**. It creates the private Space
   and uploads the app. The first build takes about 10 minutes.
5. Open `https://huggingface.co/spaces/<your-hf-username>/where-was-this`.

After that, every merge to `main` redeploys automatically with the newest code.

Notes:
- Free Spaces sleep after 48 hours without visits; the first visit then takes
  a minute or two to wake up, and the first guess loads the model (~1 min).
- After waking, a guess takes a few seconds on the free CPU.
- Android may remove GPS data from photos picked in the browser, so most of
  your phone photos will use the AI guess rather than the exact GPS.

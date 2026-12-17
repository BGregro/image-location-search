# Phone demo

A small web page: upload or take a photo, see the guessed location and the
other top guesses on a map. It calls `geolocate.locate()`, the same function
as the CLI, so model improvements show up here automatically.

## Run it on your computer

Install the project once (see the main README), then:

```bash
pip install gradio
python demo/app.py
```

Open http://localhost:7860 on the computer. The first start downloads the
models (a few GB, one time) and takes a few minutes.

## Use it from your phone

Your phone and computer must be on the same Wi-Fi.

1. Find the computer's local IP address:
   - Windows: run `ipconfig`, look for "IPv4 Address" (like `192.168.1.23`).
   - macOS: System Settings → Wi-Fi → Details → IP address.
   - Linux: `hostname -I`.
2. On the phone, open `http://<that-ip>:7860`.
3. If it doesn't load, allow Python through the computer's firewall
   (Windows asks the first time you run it: tick "Private networks").

To require a password (username `me`):

```bash
DEMO_PASSWORD=something python demo/app.py          # macOS / Linux
$env:DEMO_PASSWORD="something"; python demo/app.py  # Windows PowerShell
```

Away from home: `DEMO_SHARE=1` asks Gradio for a temporary public
`https://….gradio.live` link (valid up to a week, while the app runs). Use it
together with `DEMO_PASSWORD`.

Note: Android may remove GPS data from photos picked in the browser, so most
phone photos get the AI guess rather than the exact GPS position.

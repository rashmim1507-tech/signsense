# 🤟 SignSense: Bidirectional Sign Language Communication

Built for the **AMD Developer Hackathon ACT II (July 2026)**.

SignSense lets a signer and a speaker talk to each other in real time:

- **Sign → Text & Speech**: the webcam streams frames over a WebSocket; **MediaPipe** finds 21 hand landmarks, a classifier recognizes the sign, and the recognized sentence is read aloud.
- **Speech → Sign**: the microphone recording is transcribed by **Whisper** on the GPU, translated into **ASL gloss**, and shown as a sequence of sign cards with fingerspelling for names.

![SignSense screenshot](docs/screenshot.png)

## Architecture

```
 Browser (static/)                          FastAPI backend (signsense/)                   AMD GPU (ROCm)
 ─────────────────                          ────────────────────────────                   ──────────────
 webcam ─ JPEG frames ── WS /ws/sign ─────▶ hand_tracker.py  (MediaPipe landmarks)
                                            sign_classifier.py (rules / k-NN + smoothing)
        ◀─ landmarks, label, sentence ────
 mic ── webm audio ── POST /api/speech-to-sign ▶ speech.py (Whisper) ───────────────────▶ PyTorch ROCm
                                            gloss_dictionary.py (rule-based English → ASL)
                                            llm_translator.py (optional, vLLM) ─ HTTP ──▶ vLLM server
        ◀─ transcript, gloss, sign cards ─
```

| Module | What it does |
|---|---|
| `signsense/hand_tracker.py` | MediaPipe Tasks hand landmarker; downloads its model on first run |
| `signsense/sign_classifier.py` | Rule-based handshape classifier (works with no training), a k-NN classifier you can train, a stabilizer that only commits a sign held steady, and a sentence builder |
| `signsense/gloss_dictionary.py` | Rule-based English → ASL gloss: drops articles and "to be", moves time words first and wh-words last, 80 word signs, fingerspelling fallback |
| `signsense/llm_translator.py` | Optional LLM gloss translation through vLLM's OpenAI-compatible API, falling back to the dictionary on any error or timeout |
| `signsense/speech.py` | Whisper speech-to-text on GPU (ROCm or CUDA) or CPU |
| `signsense/server.py` | FastAPI app: WebSocket + REST endpoints, lazy model loading, GPU memory released on shutdown |
| `scripts/` | Data collection and k-NN training, vLLM launcher, GPU cleanup for orphaned processes |

### Why a dictionary instead of the LLM?

The first version sent every sentence to an LLM served by vLLM. During the live demo that path added latency and was the most fragile part of the stack, so translation was switched to a deterministic, rule-based dictionary. The LLM layer is still here: set `USE_LLM=true` to turn it on. The dictionary is always the fallback.

## Quick start (CPU, any OS)

Requirements: Python 3.10–3.12, `ffmpeg` (for Whisper to decode browser audio).

```bash
git clone https://github.com/rashmim1507-tech/signsense.git
cd signsense
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
uvicorn signsense.server:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000>. Browsers only allow the camera and microphone on `localhost` or HTTPS.

On a headless Linux server MediaPipe also needs `sudo apt install libegl1 libgles2`.

## Running on an AMD GPU (ROCm)

1. Install ROCm for your GPU ([AMD docs](https://rocm.docs.amd.com/)) and check it with `rocm-smi`.
2. Install the ROCm build of PyTorch **before** the other requirements (pick the index that matches your ROCm version from [pytorch.org](https://pytorch.org/get-started/locally/)):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
   pip install -r requirements.txt
   python -c "import torch; print(torch.cuda.is_available(), torch.version.hip)"
   ```
   ROCm GPUs appear through the `torch.cuda` API, so `True` plus a HIP version means Whisper will run on the AMD GPU. `/api/health` reports the GPU and free memory.
3. Optional LLM layer:
   ```bash
   scripts/serve_vllm.sh          # local vLLM, or AMD's rocm/vllm Docker image
   # then in .env: USE_LLM=true
   ```
   The script caps vLLM at 45% of GPU memory so Whisper still fits.

### Troubleshooting notes from the hackathon

- **Environment conflicts**: install PyTorch first from the ROCm index; installing `openai-whisper` first pulls the default CUDA build of torch. Use a fresh virtualenv per project.
- **GPU memory "leaks"**: usually orphaned Python or vLLM workers that survived a crash or Ctrl+C. Run `scripts/gpu_cleanup.sh` to list processes holding the GPU, and `scripts/gpu_cleanup.sh --kill` to stop them one by one.
- **Unsupported GPU**: consumer cards sometimes need `HSA_OVERRIDE_GFX_VERSION` set (for example `10.3.0` for RDNA2).

## Training your own signs (recommended)

The built-in rules recognize `A B D F I L O U V W Y`, **HELLO** (open hand) and **I LOVE YOU**. For better accuracy and more signs, train the k-NN classifier on your own hand:

```bash
python scripts/collect_samples.py      # hold a sign, press its letter key; 1 = HELLO, 2 = ILY; q quits
python scripts/train_knn.py            # prints hold-out accuracy, writes models/signs_knn.npz
```

Restart the server: it uses the trained model automatically (`/api/health` shows `"classifier": "knn"`). Record samples in different lighting and at different distances, ideally from more than one person.

## API

| Endpoint | Input | Output |
|---|---|---|
| `WS /ws/sign` | `{"frame": "<base64 jpeg>"}` or `{"action": "space" \| "backspace" \| "clear"}` | `{hands, label, confidence, committed, sentence}` |
| `POST /api/speech-to-sign` | multipart `audio` file | `{text, gloss, tokens, engine}` |
| `POST /api/text-to-sign` | `{"text": "..."}` | `{text, gloss, tokens, engine}` |
| `GET /api/health` | | classifier, translation engine, GPU info |

Interactive docs: <http://localhost:8000/docs>.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

The tests run without MediaPipe, Whisper or a GPU (they use synthetic hand landmarks), and GitHub Actions runs them on every push.

## Limitations

- Static handshapes only: signs with motion (J, Z, most words) need a sequence model.
- ASL grammar is heavily simplified; the gloss is an aid, not a real interpretation.
- Sign descriptions are memory aids. Learn from Deaf signers and qualified ASL teachers.

## License

MIT

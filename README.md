# Boot-to-Browser Autonomous Voice Co-Pilot

Boot-to-Browser is a voice-controlled desktop agent for visually impaired users. It listens for a goal, captures the real screen, grounds actions on numbered Set-of-Mark boxes, asks Gemini to select the next action, applies a confirmation safety gate, performs the action, and verifies the result.

In one line: **a screen reader reads the screen; Boot-to-Browser sees the screen and uses it for you, by voice.**

**Team CODE DIVAS**, Faculty of Technology, University of Delhi · ACM-W India NariYukti, 11th Edition · Track: Beyond Text: Multimodal AI

| Member | Role |
|---|---|
| Shambhavi Goel (team lead) | Agent loop, screen grounding (Set-of-Mark boxes), Gemini planner |
| Bhumi Kansal | Voice in and out, safety gate and kill switch, startup, tests and evaluation |

## The problem

Meera is a blind college student filling a scholarship form. Her screen reader can only read the labels that developers type into a page's code. When a button has no label, all she hears is "button… button… button…". She cannot find Name, Email or Submit, so she asks a friend and shares her password.

- 2.2 billion people worldwide have a vision impairment (WHO World Report on Vision, 2019).
- India has about 4.8 million blind people and 74 million more with vision loss (National Blindness and Visual Impairment Survey, 2017 estimate).
- 94.8% of the top one million home pages have detectable accessibility failures (WebAIM Million, 2025).

Screen readers also struggle with dynamic web apps, canvas-drawn screens and tasks that jump between apps.

## What makes it different

Most of the building blocks exist: speech recognition, vision AI, screen readers and AI agents. What is new is putting them together for someone who **cannot see the screen at all**.

1. **Sees the screen, not the code.** Buttons are found from pixels (OCR + OpenCV + numbered boxes), so unlabelled icons and badly built pages still work.
2. **Does the task.** It clicks, types and fills forms. Screen readers and AI describers only tell you what is there.
3. **Voice only, from power-on.** It starts at sign-in, says "Co-pilot ready", and every step is spoken. No shortcuts to learn, no screen to watch.
4. **Checks its own work.** After each action it takes a new screenshot and compares it; it retries, then stops and says so.
5. **Safety without sight.** Before paying, sending, submitting or deleting it asks "Say yes or no"; silence means no. Say "Stop" or press `Ctrl+Shift+X` at any time.
6. **Free and ordinary.** Open-source tools plus the Gemini free tier, on a normal Windows laptop.

| Existing tool | What it does | Where Boot-to-Browser differs |
|---|---|---|
| Screen readers (JAWS, NVDA, VoiceOver, TalkBack) | Read labels from the code; the user does every step | Works without labels and does the steps |
| Voice assistants (Siri, Alexa, Google Assistant) | Run pre-built commands | Works on websites nobody pre-built a command for |
| Voice control (Windows Voice Access, Apple Voice Control) | "Click Submit", so the user must see the screen | The user only says the goal |
| AI describers (Be My AI, Seeing AI, Lookout) | Describe a photo or screen | Acts on the screen |
| AI desktop agents (ChatGPT agent, Claude computer use, Copilot) | Built for sighted users who watch and take over | Every step, confirmation and stop works by voice |
| Indian assistive apps (Kibo, Jyoti AI, Eye-D, Hear2Read, Louie) | Reading, the physical world, Indian voices, chosen phone apps | Operates any website or app on a laptop |
| Research prototypes (Savant, OLLA) | LLM agents that drive the screen reader | Pixel-based, so labels are not needed; voice-only from boot |

This is a working prototype. Offline models, Hindi commands and a wake word are next steps (see [Roadmap](#roadmap)).

## How it works

Every step is one small, checkable action:

1. **Listen**: Faster-Whisper turns speech into text.
2. **Look**: a screenshot is taken and every button, link and text box gets a numbered box.
3. **Think**: Gemini sees the numbered screenshot and returns one action as JSON, for example `{"action": "click", "target_id": 33, "thought": "Click search box"}`.
4. **Safety**: risky actions wait for a spoken yes.
5. **Act**: PyAutoGUI moves the cursor, clicks and types; Playwright drives the browser.
6. **Verify**: a new screenshot checks that the screen changed and whether the goal is done; if not, it goes back to step 3.

## Tech stack

| Part | Tool | What it does |
|---|---|---|
| Ears | Faster-Whisper | Speech to text, on the laptop |
| Eyes | MSS, RapidOCR, OpenCV | Screenshots, on-screen text, boxes for buttons and icons |
| Brain | Google Gemini Flash (`google-genai`, `response_schema=Action`) | Chooses the next action as structured JSON |
| Loop | LangGraph, Pydantic | Observe → Plan → Act → Verify, with shared state |
| Hands | PyAutoGUI, Playwright | Cursor, clicks and typing; browser control |
| Voice | Edge-TTS (Piper and `pyttsx3` fallbacks) | Speaks every step |
| Safety | `safety/` | Yes/no gate, `Ctrl+Shift+X` and spoken "stop", JSONL logs |

Built with Python 3.11 on Windows. 77 automated tests cover speech, vision, safety, the planner and the loop (`python -m pytest`).

## Architecture

```mermaid
flowchart LR
    L[Listen: F9 or typed text] --> O[Observe: capture, OCR, detect]
    O --> P[Plan: Gemini with annotated screenshot]
    P --> G[Safety gate: confirm sensitive actions]
    G --> A[Act: click, type, scroll, press, wait]
    A --> V[Verify: recapture and compare pixels]
    V -->|Not complete| P
    V -->|Goal complete| D[Done]
    V -->|Stuck or repeated action| F[Failed]
```

The loop is implemented in `graph.py` using LangGraph. Shared Pydantic types are in `schema.py`. Vision modules capture the screen, run OCR/detection, and save numbered screenshots. Planning uses Gemini; actions use pyautogui or Playwright; safety and JSONL logging live under `safety/`.

## Windows setup

Python 3.11 is the target runtime.

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m playwright install chromium
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` and `GEMINI_MODEL` in `.env`. See `.env.example`.

## Gemini API key

1. Create a Gemini API key in Google AI Studio.
2. Copy `.env.example` to `.env`.
3. Set `GEMINI_API_KEY` to the key and `GEMINI_MODEL` to a valid Gemini model name.
4. Optionally set `TTS_VOICE`; the default is `en-IN-NeerjaNeural`.

```dotenv
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=your-gemini-model-name
TTS_VOICE=en-IN-NeerjaNeural
```

Never commit `.env` or log API keys. Passwords and OTPs are not sent to the cloud planner; the system prompt asks for `ask_user` instead.

## Download models

- Faster-Whisper loads the `base` model on first use with CPU and `int8` settings.
- Optional icon grounding uses `models/icon_detect.pt`. Add compatible YOLO weights to `models/`; otherwise OpenCV Canny contours are used.
- Piper fallback is available when a local `.onnx` voice model exists in `models/`.
- Edge TTS falls back to Piper, then `pyttsx3`, when internet or network synthesis is unavailable.

## Run the co-pilot

```powershell
python main.py
```

At startup the application plays a chime, opens Chromium to Google, says "Co-pilot ready", and waits for F9 push-to-talk. Say `exit` or `quit` to stop.

Before a demo, check the Gemini key, model and internet in one go:

```powershell
python main.py --check
```

It prints `OK: Gemini is ready` or one sentence saying what is wrong (key missing, key rejected, model not found, no internet, out of quota). The same check runs every time the co-pilot starts and is spoken aloud if it fails.

For testing without a microphone:

```powershell
python main.py --text "Open Google and search for today's weather"
```

## Check click alignment

Windows display scaling (125%, 150%) can make every click land beside the box Gemini chose. Bring the browser to the front and run:

```powershell
python scripts/debug_grounding.py
```

It compares the screenshot size with the mouse's screen size, saves `logs/grounding_check.png` with a red cross on every click point, and glides the pointer over boxes 1-10 without clicking (`--boxes 3,7,12` to pick boxes, `--no-hover` for the picture only).

At most 60 boxes are drawn per screenshot (set `MAX_BOXES` in `.env` to change it). Specks and large decorative panels are dropped, named controls are kept first, and boxes are numbered top-to-bottom, left-to-right.

## Demo pages

- `eval/demo_form.html`: registration form for the spoken yes/no safety gate; the success page repeats what was typed.
- `demo/icons_page.html`: six icon buttons with no text or labels, and a "Pay now" button drawn on a canvas. Screen readers cannot name any of them; Boot-to-Browser finds them from the pixels.

The planner is told where both pages are, so "open the demo form" or "open the icons page" works by voice. The judge script is in `demo/demo_script.md`.

## Run evaluation

The 12-task suite is in `eval/tasks.yaml`, and the local demo form is `eval/demo_form.html`.

```powershell
python eval/run_eval.py
```

After each click, enter `y`, `n`, or `s(skip)` in the terminal to record whether grounding was correct. Results are written to `eval/results.csv`.

## Evaluation results

| Metric | Result |
|---|---:|
| Tasks evaluated | `[PLACEHOLDER]` |
| Grounding accuracy | `[PLACEHOLDER]%` |
| Task completion rate | `[PLACEHOLDER]%` |
| Median latency per stage | `[PLACEHOLDER] ms` |
| P90 latency per stage | `[PLACEHOLDER] ms` |
| Median latency per task | `[PLACEHOLDER] ms` |
| P90 latency per task | `[PLACEHOLDER] ms` |

`python eval/run_eval.py` fills this table and `eval/summary.md` from real runs. Placeholders mean the suite has not been run on the demo laptop yet.

## Safety features

- Sensitive actions require explicit confirmation. Keywords include send, pay, payment, transfer, delete, remove, submit, confirm, purchase, buy, password, and OTP; `is_sensitive=true` also triggers confirmation.
- Confirmation accepts only a reply containing `yes` or `confirm`, with an eight-second timeout.
- Press `Ctrl+Shift+X` or say "stop" to abort active work immediately.
- Aborting stops queued speech and blocks subsequent desktop actions.
- The graph stops after 20 steps, two unchanged-screen retries, or three identical consecutive actions.

## Boot setup

Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\startup\install_windows.ps1
```

This registers `BootToBrowserCopilot` for log-on, waits 10 seconds, and configures restart on failure. Remove it with:

```powershell
powershell -ExecutionPolicy Bypass -File .\startup\uninstall_windows.ps1
```

Linux:

```bash
bash startup/install_linux.sh
```

True power-on behaviour requires OS auto-login and a graphical desktop session. Task Scheduler and systemd user services run after sign-in.

## Known Limitations

- Gemini is a cloud dependency; planning requires internet access and a valid API key.
- A complete loop step commonly takes about 4 to 8 seconds across capture, OCR/detection, cloud reasoning, action, and verification.
- Windows mixed-DPI monitors and scaling can affect screenshot coordinates despite DPI-awareness handling.
- OS auto-login is required for genuinely unattended power-on; startup tasks cannot create a desktop session before authentication.
- Annotated screenshots are sent to the Gemini cloud model. Avoid sensitive screens and never send passwords or OTPs to the cloud; users should consider the screenshot privacy boundary before use.
- OCR and icon detection depend on resolution, theme contrast, fonts, and availability of `models/icon_detect.pt`.
- The OpenCV fallback may detect decorative rectangles rather than clickable controls.

## Roadmap

- **Next:** an offline vision model (Qwen2.5-VL) so screenshots never leave the laptop; Hindi voice commands; a wake word (OpenWakeWord).
- **Then:** OmniParser v2 for better icon detection; more Indian languages; a "what is on this screen?" command; a spoken hand-off for passwords and OTPs; running alongside NVDA.
- **Later:** testing with blind users through NGOs, published success rates on real sites, an Android version, Braille display output.

## References

- Yang et al., *Set-of-Mark Prompting Unleashes Extraordinary Visual Grounding in GPT-4V*, 2023. arXiv:2310.11441
- Lu et al., *OmniParser for Pure Vision Based GUI Agent*, 2024. arXiv:2408.00203
- Zhang et al., *Screen Recognition: Creating Accessibility Metadata for Mobile Applications from Pixels*, CHI 2021
- Xie et al., *OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments*, NeurIPS 2024
- Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper), ICML 2023
- Kodandaram et al., *Enabling Uniform Computer Interaction Experience for Blind Users through Large Language Models* (Savant), 2024. arXiv:2407.19537
- Kodandaram et al., *When AI Agents Fall Short: Evaluating Computer-Use Agents for Nonvisual Interaction*, 2026. arXiv:2612.07780
- Peng et al., *Morae: Proactively Pausing UI Agents for User Choices*, UIST 2025. arXiv:2508.21456
- Mohanbabu et al., *A11y-CUA Dataset: Characterizing the Accessibility Gap in Computer Use Agents*, CHI 2026. arXiv:2602.09310
- WHO, *World Report on Vision*, 2019
- WebAIM, *The WebAIM Million*, 2025, and *Screen Reader User Survey #10*, 2024
- Rights of Persons with Disabilities Act, 2016, Sections 42 and 46

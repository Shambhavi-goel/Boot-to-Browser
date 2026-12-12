# Three-Minute Judge Demo Script

Three tasks, each kept only if it passes at least 8 out of 10 rehearsal runs
(`python eval/run_eval.py --demo --repeat 10 --no-grounding`):

1. **Wikipedia search**: reading a real website by voice
2. **Demo form + spoken yes/no**: the safety gate
3. **Icons page + Stop**: pixel grounding where screen readers fail, then the kill switch

## Before going on stage (10 minutes)

- Laptop on charger, Focus Assist on, display scale **100%**, browser zoom 100%, window maximised.
- Phone hotspot ready; headset mic plugged in.
- `python main.py --check` must print `OK: Gemini is ready`. If not, it says exactly what is wrong (key missing, wrong model, no internet, out of quota → switch to the backup key).
- `python scripts/debug_grounding.py` once on the demo screen: the pointer must land on the boxes.
- Start the co-pilot with `python main.py` and wait for "Co-pilot ready" (this also loads Whisper, which is slow the first time).
- Backup video open in a paused player, ready to switch to.

## 0:00-0:25: Introduction

"This is Boot-to-Browser, a voice co-pilot for visually impaired users. Screen readers depend on the page's code and its accessibility labels; when a button has no label, they fail. Boot-to-Browser reads the screen from pixels instead: it takes a screenshot, puts a numbered box on every control, asks Gemini which box to use, asks the user before anything risky, acts, and checks that the screen changed."

## 0:25-0:40: Startup (show in the backup video)

"When the laptop signs in, the co-pilot starts by itself, plays a chime and says 'Co-pilot ready'. Everything after that is by voice."

## 0:40-1:20: Task 1: Wikipedia

Press **F9** and say: *"Open Wikipedia, search for Chandrayaan 3 and read me the first paragraph."*

While it works: "On the second screen you can see what the agent sees: the numbered boxes. It says each step out loud, so a blind user always knows what is happening."

It finishes by reading the paragraph aloud.

## 1:20-2:00: Task 2: Form and safety gate

Press **F9** and say: *"Open the demo form, fill in the name Bhumi Kansal and the email bhumi@example.com, then submit."*

It fills the fields, then asks: "Submit this form? Say yes or no."

"Anything that submits, pays, sends or deletes needs a spoken yes. Silence or 'no' cancels it."

Say **"Yes."** The success page shows the typed name and email.

## 2:00-2:40: Task 3: Icons page and Stop

Press **F9** and say: *"Open the icons page and open settings."*

"None of these buttons has any text or label. A screen reader only says 'button, button, button'. Our agent recognises the gear icon from the pixels." The page shows **You opened: Settings**.

Press **F9** and say: *"Click the Pay now button."*

"This button is drawn on a canvas, so it does not exist in the page code at all. And because it pays, it asks first." When it asks, press **Ctrl+Shift+X** (or say **"Stop"**).

It says "Stopped. Task saved." "The stop key works at any moment, even mid-sentence, and the unfinished task is saved to logs/last_task.json."

## 2:40-3:00: Results and close

Show the results slide (numbers from `eval/summary.md`): tasks passed out of 10, average seconds per step.

"Boot-to-Browser: from power-on to the web, by voice, safely."

## If something goes wrong

- A step fails once: let it retry; it replans by itself.
- A task fails twice: "Let me show you a recorded run." Switch to the backup video calmly.

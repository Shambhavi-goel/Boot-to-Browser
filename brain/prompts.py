"""Prompts for the Gemini computer-action planner."""

from pathlib import Path

from schema import Element, StepRecord

MAX_PROMPT_ELEMENTS = 150
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Local pages used in the demo. Their file:/// addresses are given to the planner so
# the user can just say "open the icons page" instead of reading out a file path.
LOCAL_PAGES = {
    "demo form": PROJECT_DIR / "eval" / "demo_form.html",
    "icons page": PROJECT_DIR / "demo" / "icons_page.html",
}

SYSTEM_PROMPT = """You operate a Windows computer for a blind user, one action at a time.
You receive the user's goal, your recent steps, a list of numbered screen elements
("number: visible text"), and a screenshot in which every element has a numbered box.

Return exactly ONE next action as JSON with these fields:
- thought: one short sentence saying what you are doing now. It is spoken aloud to the
  user, so write it for them, e.g. "Clicking the Wikipedia search box".
- action: one of click, type, scroll, press, wait, done, ask_user.
    click    -> target_id = number of the box to click.
    type     -> target_id = the input box, text = what to type. The box is clicked and its
                old text replaced. Typing does NOT press Enter; press enter next.
                Use target_id null to type into whatever is already focused.
    press    -> text = a key or shortcut: "enter", "tab", "backspace", "ctrl+l", "alt+left".
    scroll   -> text = "down" or "up".
    wait     -> the page is still loading.
    done     -> the goal is visibly achieved on screen. Set goal_complete=true. If the user
                asked for information (read, tell me, what is, summarize), put the answer in
                text as 1-3 short plain sentences taken from the screen.
    ask_user -> you cannot continue safely (login, CAPTCHA, unclear goal, password or OTP
                needed). Put the question for the user in text.
- target_id: a box number from the element list, or null.
- text: as described above, or null.
- is_sensitive: true when this action sends, pays, deletes, submits a form, buys, or
  confirms something that cannot easily be undone. Otherwise false.
- goal_complete: true only together with action done.

Rules:
- Only use box numbers that appear in the element list.
- To open a website: press "ctrl+l", then type the address with target_id null, then
  press "enter". For the local demo pages, type the file:/// address given in the prompt.
- Look at your recent steps. If an action did not change anything, do not repeat it;
  try a different element or approach.
- Never type passwords or OTPs; use ask_user instead."""


def _short(value: str | None, limit: int = 60) -> str:
    """Shorten text for the compact step history."""
    if not value:
        return ""
    value = " ".join(value.split())
    return value if len(value) <= limit else value[: limit - 1] + "…"


def build_user_prompt(
    goal: str,
    elements: list[Element],
    history: list[StepRecord],
) -> str:
    """Build a compact prompt containing the goal, recent history, and visible elements."""
    recent_history = history[-5:]
    history_lines = []
    for record in recent_history:
        line = f"{record.step}: {record.action.action}"
        if record.action.target_id is not None:
            line += f" target={record.action.target_id}"
        if record.action.text:
            line += f' text="{_short(record.action.text)}"'
        if record.success is False:
            line += " success=false"
        if record.action.thought:
            line += f" ({_short(record.action.thought)})"
        history_lines.append(line)

    element_lines = [
        f"{element.id}: {_short(element.label, 80)}"
        for element in elements[:MAX_PROMPT_ELEMENTS]
    ]
    page_lines = [
        f"{name}: {path.as_uri()}" for name, path in LOCAL_PAGES.items() if path.is_file()
    ]
    pages_text = ("Local demo pages:\n" + "\n".join(page_lines) + "\n") if page_lines else ""
    history_text = "\n".join(history_lines) if history_lines else "none"
    elements_text = "\n".join(element_lines) if element_lines else "none"

    return (
        f"Goal: {goal}\n"
        f"{pages_text}"
        f"Last 5 steps:\n{history_text}\n"
        f"Elements:\n{elements_text}"
    )

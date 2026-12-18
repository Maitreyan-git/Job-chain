import warnings
warnings.filterwarnings("ignore")

import json
import re
import time
from google import genai

client = genai.Client()           # reads GEMINI_API_KEY automatically
MODEL = "gemini-3.5-flash-lite"   # if you get a 404, check AI Studio for the current name


# ---------- Building block: one reusable LLM call ----------
def llm(prompt: str) -> str:
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text.strip()


# ---------- Helper: safely read JSON from the model's reply ----------
def parse_json_list(text: str):
    text = re.sub(r"```(?:json)?", "", text).strip()   # remove ``` fences if present
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    # Validate the structure: a list of {"title": ..., "instruction": ...}
    if not isinstance(data, list) or not data:
        return None
    for item in data:
        if not isinstance(item, dict) or "title" not in item or "instruction" not in item:
            return None
    return data[:6]   # safety cap: never more than 6 subtasks


# ---------- The Orchestrator: decides the subtasks ----------
def orchestrate(request: str):
    prompt = (
        "You are a campus event planning lead. Break the event request below "
        "into 3 to 6 planning subtasks that THIS specific event actually needs. "
        "Do not include unnecessary subtasks.\n"
        "Reply with ONLY a JSON array, no other text, in this format:\n"
        '[{"title": "short title", "instruction": "what the specialist must work out"}]\n\n'
        f"EVENT REQUEST: {request}"
    )
    for attempt in range(2):                      # retry once if the JSON is broken
        subtasks = parse_json_list(llm(prompt))
        if subtasks:
            return subtasks
        print("  (orchestrator output was not valid JSON, retrying...)")
    return None


# ---------- A Worker: does one subtask ----------
def worker(request: str, subtask: dict) -> str:
    prompt = (
        "You are a specialist helping plan a campus event.\n"
        f"OVERALL EVENT: {request}\n"
        f"YOUR SUBTASK: {subtask['title']}\n"
        f"INSTRUCTIONS: {subtask['instruction']}\n\n"
        "Give a practical, concrete answer in under 120 words. "
        "Use short bullet points. State any assumptions you make."
    )
    return llm(prompt)


# ---------- The Synthesizer: combines worker outputs ----------
def synthesize(request: str, results: list) -> str:
    combined = "\n\n".join(f"## {title}\n{text}" for title, text in results)
    prompt = (
        "Combine the specialist sections below into one clean event plan.\n"
        "Keep every section's content, fix any contradictions between sections, "
        "and add a 3-line summary at the top and a short 'Next steps' list at the end.\n\n"
        f"EVENT: {request}\n\nSECTIONS:\n{combined}"
    )
    return llm(prompt)


# ---------- The full workflow ----------
def plan_event(request: str) -> str:
    print("\nORCHESTRATOR: deciding subtasks...")
    subtasks = orchestrate(request)
    if not subtasks:
        return "Stopped: the orchestrator could not produce a valid plan. Try rewording the request."

    for i, s in enumerate(subtasks, 1):
        print(f"  {i}. {s['title']}")

    results = []
    for s in subtasks:
        print(f"\nWORKER: {s['title']}...")
        results.append((s["title"], worker(request, s)))
        time.sleep(2)            # pause to avoid free-tier rate limits

    print("\nSYNTHESIZER: combining everything...")
    return synthesize(request, results)


# ---------- Input from the user ----------
if __name__ == "__main__":
    while True:
        request = input("\nDescribe your event (or type 'quit'): ").strip()
        if request.lower() == "quit":
            break
        if not request:
            print("Please type something.")
            continue

        final_plan = plan_event(request)
        print("\n" + "=" * 60)
        print(final_plan)
        print("=" * 60)

        with open("plan.md", "w", encoding="utf-8") as f:
            f.write(final_plan)
        print("Saved to plan.md")
from google import genai

client = genai.Client()          # reads GEMINI_API_KEY automatically
MODEL = "gemini-3.5-flash-lite"# if this errors, check AI Studio for the current model name


# ---------- Building block: one reusable LLM call ----------
def llm(prompt: str) -> str:
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text.strip()


# ---------- Sample inputs (replace with your own) ----------
COMPANY = "NeuralEdge Labs"

JOB_DESCRIPTION = """
Machine Learning Engineer at NeuralEdge Labs.
Required: strong experience with PyTorch, CUDA programming, training and
optimizing deep learning models, distributed GPU training, and research
publications in computer vision or NLP. Experience with MLOps pipelines is a plus.
"""

RESUME = """
Final-year CSE student.
Projects: Built an event management web app using MERN stack (MongoDB, Express,
React, Node). Built a Flask + MySQL attendance system. Used Firebase for
authentication in a college club portal.
Skills: Python, Java, JavaScript, Git, REST APIs.
Led a 6-member team for a campus tech event.
"""


# ---------- Step 1: Extract requirements ----------
def extract_requirements(job_description: str) -> str:
    prompt = (
        "From this job description, list the 5 most important requirements "
        "as short bullet points. Output only the bullets.\n\n"
        f"{job_description}"
    )
    return llm(prompt)


# ---------- Step 2: Match requirements to resume ----------
def match_with_resume(requirements: str, resume: str) -> str:
    prompt = (
        "For each requirement below, check the resume. Output one line per "
        "requirement that the resume genuinely supports, in the format:\n"
        "- <requirement>: <evidence from resume>\n"
        "Skip requirements the resume does NOT support. Do not invent anything.\n\n"
        f"REQUIREMENTS:\n{requirements}\n\nRESUME:\n{resume}"
    )
    return llm(prompt)


# ---------- Gate 1: is the match strong enough? ----------
def gate_matches(matches: str) -> bool:
    lines = [l for l in matches.splitlines() if l.strip().startswith("-")]
    return len(lines) >= 3          # need at least 3 real matches


# ---------- Step 3: Write the cover letter ----------
def write_letter(company: str, matches: str, extra_instruction: str = "") -> str:
    prompt = (
        f"Write a professional cover letter (150-250 words) to {company}. "
        "Use ONLY the evidence below. Do not invent skills or experience. "
        f"{extra_instruction}\n\nEVIDENCE:\n{matches}"
    )
    return llm(prompt)


# ---------- Gate 2: check the letter ----------
def gate_letter(letter: str, company: str) -> tuple[bool, str]:
    words = len(letter.split())
    if words < 120 or words > 300:
        return False, f"Length is {words} words; keep it between 150 and 250."
    if company.lower() not in letter.lower():
        return False, f"Mention the company name '{company}'."
    return True, ""


# ---------- The chain ----------
def run_chain(company, job_description, resume):
    print("STEP 1: Extracting requirements...")
    requirements = extract_requirements(job_description)
    print(requirements, "\n")

    print("STEP 2: Matching with resume...")
    matches = match_with_resume(requirements, resume)
    print(matches, "\n")

    print("GATE 1: Enough matches?")
    if not gate_matches(matches):
        return "Stopped: fewer than 3 requirements match your resume. This job may not be a good fit yet."
    print("Passed\n")

    print("STEP 3: Writing cover letter...")
    letter = write_letter(company, matches)

    print("GATE 2: Checking letter...")
    ok, problem = gate_letter(letter, company)
    if not ok:
        print(f"Failed ({problem}) - rewriting once...")
        letter = write_letter(company, matches, extra_instruction=problem)
        ok, problem = gate_letter(letter, company)
        if not ok:
            return f"Stopped: letter still failed the check ({problem})"
    print("Passed\n")

    return letter


if __name__ == "__main__":
    result = run_chain(COMPANY, JOB_DESCRIPTION, RESUME)
    print("=" * 50)
    print("FINAL OUTPUT")
    print("=" * 50)
    print(result)
import warnings
warnings.filterwarnings("ignore")

import time
from google import genai

client = genai.Client()           # reads GEMINI_API_KEY automatically
MODEL = "gemini-3.5-flash-lite"   # if you get a 404, check AI Studio for the current name


# ---------- Building block: one reusable LLM call ----------
def llm(prompt: str) -> str:
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text.strip()


# ---------- Step 1: The classifier (the router) ----------
VALID_ROUTES = ["refund", "technical", "general", "unclear"]

def classify(query: str) -> str:
    prompt = (
        "You classify customer support messages for an online store.\n"
        "Choose exactly ONE label:\n"
        "- refund: wants money back, return, replacement, damaged or wrong item, double charge\n"
        "- technical: app/website errors, crashes, login problems, payment page failing\n"
        "- general: store timings, delivery areas, product info, how things work\n"
        "- unclear: greetings, or too vague to tell\n\n"
        "Reply with ONLY the label, in lowercase, nothing else.\n\n"
        f"MESSAGE: {query}"
    )
    label = llm(prompt).lower().strip().strip(".")
    # Safety net: if the model returns anything unexpected, don't crash
    return label if label in VALID_ROUTES else "unclear"


# ---------- Step 2: Specialist handlers ----------
REFUND_POLICY = """
ShopEasy refund policy:
- Damaged or wrong items: full refund or replacement within 7 days of delivery.
- Customer must share the order ID and a photo of the item.
- Refunds reach the original payment method in 5-7 business days.
- Double charges are reversed automatically within 3 business days.
"""

STORE_INFO = """
ShopEasy info:
- Delivery hours: 9 AM to 9 PM, all days.
- Delivery areas: major cities across India.
- Standard delivery takes 2-4 days. Express takes 1 day.
- Customer care email: support@shopeasy.example
"""

def handle_refund(query):
    return llm(
        "You are a polite refund specialist for ShopEasy. Use ONLY this policy. "
        "Tell the customer exactly what to do next, in under 80 words.\n\n"
        f"{REFUND_POLICY}\nCUSTOMER: {query}"
    )

def handle_technical(query):
    return llm(
        "You are a technical support specialist. Give 3 short numbered "
        "troubleshooting steps for the problem, then say to contact support if "
        "it persists. Under 80 words.\n\n"
        f"CUSTOMER: {query}"
    )

def handle_general(query):
    return llm(
        "You are a helpful ShopEasy assistant. Answer using ONLY this info. "
        "If the answer is not in it, say you'll connect them to customer care. "
        "Under 60 words.\n\n"
        f"{STORE_INFO}\nCUSTOMER: {query}"
    )

def handle_unclear(query):
    return llm(
        "The customer's message is unclear. Politely ask ONE short clarifying "
        "question to understand their problem.\n\n"
        f"CUSTOMER: {query}"
    )

HANDLERS = {
    "refund": handle_refund,
    "technical": handle_technical,
    "general": handle_general,
    "unclear": handle_unclear,
}


# ---------- The workflow ----------
def support_workflow(query: str):
    route = classify(query)
    print(f"  Route chosen: {route.upper()}")
    return HANDLERS[route](query)


# ---------- Test messages ----------
if __name__ == "__main__":
    test_queries = [
        "I received a damaged phone and I want my money back",
        "The app crashes every time I open my order history",
        "What are your delivery hours?",
        "hello",
        "I was charged twice for one order",
        "My order shows delivered but I never got it, and the app also keeps freezing",
    ]

    for q in test_queries:
        print("=" * 60)
        print("CUSTOMER:", q)
        print(support_workflow(q))
        print()
        time.sleep(2)   # small pause to avoid free-tier rate limits
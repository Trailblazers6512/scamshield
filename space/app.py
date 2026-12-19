import os, re
import gradio as gr
from transformers import pipeline

MODEL = os.getenv("MODEL_REPO", "Shantanu64/scamshield-distilroberta")
clf = pipeline("text-classification", model=MODEL)

SIGNALS = [
    (r"(http|www\.|bit\.ly|\.com|\.co)", "Contains a link"),
    (r"\d{5,}", "Contains a long number (premium-rate or phone)"),
    (r"(Â£|\$|â‚¹|â‚¬|cash|prize|won|win|free)", "Mentions money or prizes"),
    (r"(urgent|immediately|now|suspended|verify|claim)", "Creates urgency or pressure"),
    (r"(otp|password|pin|kyc|bank)", "Asks about banking or credentials"),
]

def check(text):
    if not text.strip():
        return {}, ""
    r = clf(text, top_k=None)
    scores = {d["label"]: d["score"] for d in r}
    found = [msg for pat, msg in SIGNALS if re.search(pat, text, re.I)]
    expl = "\n".join(f"âš ï¸ {m}" for m in found) or "No common scam signals found."
    return scores, expl

demo = gr.Interface(
    fn=check,
    inputs=gr.Textbox(lines=4, label="Paste an SMS"),
    outputs=[gr.Label(label="Verdict"), gr.Textbox(label="Red flags")],
    title="ðŸ›¡ï¸ ScamShield: SMS scam detector",
    description="Fine-tuned DistilRoBERTa that flags scam/spam SMS. Paste a message to check it.",
    examples=[["URGENT! You have won a Â£1000 prize. Call 09061701461 now to claim."],
              ["Your bank account is suspended. Verify at http://secure-bank-login.co"],
              ["Hey, are we still meeting for lunch at 1?"]],
)
demo.launch()

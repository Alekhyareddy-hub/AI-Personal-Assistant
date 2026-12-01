import os
from google import genai
from google.genai import types

class GeminiAssistant:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to the .env file in the project folder."
            )
        self.client = genai.Client(api_key=api_key)
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def answer(self, question, history=None, context=""):
        history = history or []
        history_text = "\n".join(
            f'{m["role"].upper()}: {m["content"]}' for m in history[-10:]
        )
        prompt = f"""
You are a helpful AI personal assistant. Be clear, accurate, and beginner-friendly.
If document context is supplied, use it to answer questions about the documents.
If the answer is not in the supplied document context, say that the documents do not
contain enough information. Do not invent document facts.

DOCUMENT CONTEXT:
{context if context else "No document context was retrieved."}

RECENT CHAT:
{history_text if history_text else "No previous conversation."}

USER QUESTION:
{question}
"""
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.3)
        )
        return response.text or "I couldn't generate a response. Please try again."

    def summarize(self, text):
        if not text.strip():
            return "No readable text was found in this PDF."
        # Keep prompt size manageable for a beginner starter project.
        prompt = (
            "Summarize this PDF text using headings and simple bullet points. "
            "Include key ideas, important facts, and conclusions. Do not invent details.\n\n"
            + text[:80000]
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )
        return response.text or "I couldn't create a summary."

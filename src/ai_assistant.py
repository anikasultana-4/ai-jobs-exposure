"""
AI assistant: Gemini through LangChain, plus the AI decision log.

The API key is read from Streamlit secrets (.streamlit/secrets.toml) or from
the GOOGLE_API_KEY environment variable. It is never stored in the code or
committed to GitHub.
"""
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "ai_log.csv"
LOG_COLUMNS = ["timestamp", "step", "model", "prompt", "ai_response", "decision", "justification"]
DEFAULT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = (
    "You are a careful data science assistant helping a graduate student with a course project. "
    "The project studies 774 US occupations: a standardized language-model AI exposure score "
    "(Felten, Raj & Seamans, 2023; mean 0, SD 1), 2021 median salary, a required-education score, "
    "the SOC major occupational group, and the Frey & Osborne (2013) automation probability. "
    "Answer the question using only the context provided. Be concise (under 250 words), "
    "give a clear recommendation, state the assumptions it relies on, and name one risk or "
    "limitation. Never claim that AI exposure means job loss, and never invent numbers that are "
    "not in the context."
)


def get_settings(secrets=None):
    """Return (api_key, model) from Streamlit secrets or environment variables."""
    secrets = secrets or {}
    key = secrets.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    model = secrets.get("GEMINI_MODEL") or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    return key, model


def build_chain(api_key, model):
    """LangChain pipeline: prompt template -> Gemini chat model -> text output."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_google_genai import ChatGoogleGenerativeAI

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Analysis step: {step}\n\nContext from my data:\n{context}\n\nMy question:\n{question}"),
    ])
    llm = ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0.2)
    return prompt | llm | StrOutputParser()


def ask(chain, step, context, question):
    return chain.invoke({"step": step, "context": context, "question": question})


def full_prompt_text(step, context, question):
    """The exact text sent to the model (for the log)."""
    return f"Analysis step: {step}\n\nContext from my data:\n{context}\n\nMy question:\n{question}"


# ------------------------------------------------------------------ the log
def load_log():
    if LOG_PATH.exists():
        return pd.read_csv(LOG_PATH)
    return pd.DataFrame(columns=LOG_COLUMNS)


def save_entry(step, model, prompt, response, decision, justification):
    log = load_log()
    entry = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"), "step": step, "model": model,
             "prompt": prompt, "ai_response": response, "decision": decision,
             "justification": justification}
    log = pd.concat([log, pd.DataFrame([entry])], ignore_index=True)
    log.to_csv(LOG_PATH, index=False)
    return log

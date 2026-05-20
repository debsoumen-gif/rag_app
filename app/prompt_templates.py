# prompt_templates.py

import re
from typing import Literal, Optional, Tuple

# -----------------------------
# Answer Modes (dynamic capable)
# -----------------------------
AnswerMode = Literal[
    "default",
    "bullet_dynamic",
    "summary_dynamic",
    "short",
    "long",
    "compare",
    "interpret_verse",
    "historical",
    "character",
    "misconceptions",
    "analogy",
    "life_application",
]

# -----------------------------
# Answer Styles
# -----------------------------
AnswerStyle = Literal[
    "neutral",
    "devotional",
    "scholarly",
    "simple",
]

# -----------------------------
# Extract number from question
# -----------------------------
def extract_number_from_question(question: str) -> Optional[int]:
    nums = re.findall(r"\b\d+\b", question)
    return int(nums[0]) if nums else None


# -----------------------------
# Template Selector
# -----------------------------
def select_template_mode(question: str) -> Tuple[AnswerMode, Optional[int]]:
    q = question.lower()
    number = extract_number_from_question(question)

    # Dynamic bullet points
    if "bullet" in q or "points" in q:
        return "bullet_dynamic", number or 10

    # Dynamic sentence summary
    if "sentence" in q or "summarize" in q or "summary" in q:
        return "summary_dynamic", number or 20

    # Comparison
    if "compare" in q or "difference" in q:
        return "compare", None

    # Verse interpretation
    if "verse" in q or "shloka" in q or "sloka" in q:
        return "interpret_verse", None

    # Character analysis
    if "who is" in q or "character" in q:
        return "character", None

    # Misconceptions
    if "misunderstand" in q or "misconception" in q:
        return "misconceptions", None

    # Analogy
    if "analogy" in q or "like" in q:
        return "analogy", None

    # Life application
    if "apply" in q or "application" in q:
        return "life_application", None

    # Default
    return "default", None


# -----------------------------
# Build the Universal Prompt
# -----------------------------
def build_answer_prompt(
    question: str,
    context: str,
    mode: AnswerMode = "default",
    style: AnswerStyle = "devotional",
    count: Optional[int] = None,
) -> str:

    prompt = f"""
You are a spiritually sensitive assistant answering questions ONLY from the provided context.

[Question]
{question}

[Context]
{context}

[General Instructions]
- Use ONLY the information in the context.
- If something is missing, clearly say so.
- Be accurate, respectful, and spiritually grounded.
"""

    # -----------------------------
    # STYLE MODULE
    # -----------------------------
    if style == "devotional":
        prompt += """
[Style]
- Use a warm, devotional, humble tone.
- Speak with reverence and clarity.
"""
    elif style == "scholarly":
        prompt += """
[Style]
- Use a precise, analytical, scholarly tone.
"""
    elif style == "simple":
        prompt += """
[Style]
- Use simple, beginner-friendly language.
"""
    else:
        prompt += """
[Style]
- Use a neutral, balanced tone.
"""

    # -----------------------------
    # MODE MODULES (Dynamic + Static)
    # -----------------------------

    # Dynamic bullet points
    if mode == "bullet_dynamic" and count:
        prompt += f"""
[Output Format]
- Provide EXACTLY {count} bullet points.
- Each bullet point must be a complete, standalone insight.
- Avoid repetition.
"""

    # Dynamic sentence summary
    elif mode == "summary_dynamic" and count:
        prompt += f"""
[Output Format]
- Provide EXACTLY {count} sentences.
- Each sentence must be meaningful and distinct.
"""

    # Short answer
    elif mode == "short":
        prompt += """
[Output Format]
- Start with a 2–3 sentence direct answer.
- Then give 3–5 key bullet points.
"""

    # Long answer
    elif mode == "long":
        prompt += """
[Output Format]
- Start with a short direct answer paragraph.
- Then provide:
  - [Key Points]: 5–10 bullet points.
  - [Supporting Explanation]: 3–6 paragraphs.
  - [Practical Application]: 1–2 paragraphs.
"""

    # Comparison
    elif mode == "compare":
        prompt += """
[Comparison]
- Compare the concepts mentioned in the question.
- Provide similarities, differences, and examples.
"""

    # Verse interpretation
    elif mode == "interpret_verse":
        prompt += """
[Verse Interpretation]
- Explain the verse in simple terms.
- Provide deeper spiritual meaning.
- Connect it to broader teachings.
"""

    # Historical context
    elif mode == "historical":
        prompt += """
[Historical Context]
- Explain when, where, and why this teaching or event occurred.
"""

    # Character analysis
    elif mode == "character":
        prompt += """
[Character Analysis]
- Describe the character’s qualities.
- Explain their role.
- Highlight spiritual lessons.
"""

    # Misconceptions
    elif mode == "misconceptions":
        prompt += """
[Common Misunderstandings]
- List common misconceptions.
- Correct them using the context.
"""

    # Analogy
    elif mode == "analogy":
        prompt += """
[Analogy]
- Provide a simple analogy to explain the concept.
"""

    # Life application
    elif mode == "life_application":
        prompt += """
[Life Application]
- Give 2–3 real-life scenarios showing how to apply this teaching.
"""

    # Default mode
    else:
        prompt += """
[Output Format]
- Start with a concise direct answer.
- Then provide 3–7 key bullet points.
"""

    # -----------------------------
    # GROUNDING
    # -----------------------------
    prompt += """
[Grounding]
- If the context does not contain enough information, say:
  "Based on the provided context, I only see the following:"
"""

    return prompt.strip()

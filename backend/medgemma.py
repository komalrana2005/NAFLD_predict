"""Safe optional LLM diet-plan generation.

Groq is used through its OpenAI-compatible chat API.
The LLM returns a structured plain-text/Markdown diet plan.
"""

from __future__ import annotations

import json
import os
import re
import streamlit as st
from groq import Groq
from backend.config import load_config


def _fallback_plan(result: dict, patient_data: dict | None = None) -> dict:
    """Create conservative guidance if Groq is unavailable."""

    patient_data = patient_data or {}

    risk_level = result.get("risk_level", "Low")
    prediction = result.get("prediction", "Not available")

    if risk_level == "High":
        summary = (
            "A structured liver-supportive eating pattern for a high-risk "
            "screening result, with smaller portions, high-fibre foods, "
            "and prompt clinical follow-up."
        )

        meals = {
            "Breakfast": (
                "Vegetable oats/upma with plain yogurt or eggs; skip juice, "
                "sweetened cereal, and pastries."
            ),
            "Lunch": (
                "Fill half the plate with non-starchy vegetables, add "
                "dal/fish/chicken/tofu, and keep rice or rotis to a modest "
                "whole-grain portion."
            ),
            "Dinner": (
                "Have a lighter early dinner of vegetables and lean protein; "
                "avoid a second serving of rice, naan, or fried foods."
            ),
            "Snacks": (
                "Choose fruit, unsalted nuts, roasted chana, or plain yogurt "
                "instead of fried or sugary snacks."
            ),
        }

        avoid = (
            "Avoid alcohol, sugary drinks, deep-fried foods, refined flour "
            "items, processed meat, desserts, and large late-night meals."
        )

    elif risk_level == "Moderate":
        summary = (
            "A practical risk-reduction plan focused on regular meals, "
            "fibre, and reducing added sugar and highly processed foods."
        )

        meals = {
            "Breakfast": (
                "Choose unsweetened poha, vegetable omelette, or oats with "
                "fruit rather than bakery foods or sweet drinks."
            ),
            "Lunch": (
                "Build a balanced plate with vegetables, dal/lean protein, "
                "and a measured serving of brown rice or whole-grain rotis."
            ),
            "Dinner": (
                "Choose a home-cooked vegetable and protein meal; keep "
                "starch portions smaller than at lunch."
            ),
            "Snacks": (
                "Prefer fruit, unsweetened buttermilk, roasted chana, "
                "or a small handful of nuts."
            ),
        }

        avoid = (
            "Limit alcohol, sweetened drinks, frequent takeaways, fried "
            "snacks, refined carbohydrates, and oversized portions."
        )

    else:
        summary = (
            "A prevention-focused plan that supports healthy liver and "
            "metabolic habits while maintaining a balanced diet."
        )

        meals = {
            "Breakfast": (
                "Start with oats, idli with sambar, eggs, or plain yogurt "
                "and fruit instead of sugary cereal or packaged snacks."
            ),
            "Lunch": (
                "Include vegetables, pulses or lean protein, and whole grains "
                "in a balanced home-cooked meal."
            ),
            "Dinner": (
                "Choose vegetables with dal, fish, chicken, tofu, or beans, "
                "and keep the evening meal comfortably light."
            ),
            "Snacks": (
                "Use fruit, nuts, roasted chana, or plain yogurt for most snacks."
            ),
        }

        avoid = (
            "Limit sugary drinks, excess alcohol, ultra-processed foods, "
            "and frequent deep-fried meals."
        )

    # Patient-specific adjustments
    if (
        patient_data.get("Diabetes_History") == 1
        or patient_data.get("Glucose", 0) > 100
    ):
        meals["Breakfast"] += (
            " Keep breakfast unsweetened and spread carbohydrate portions "
            "evenly through the day."
        )

        meals["Snacks"] += (
            " Avoid added sugar and sweetened beverages."
        )

    if patient_data.get("Triglycerides", 0) > 150:
        avoid += (
            " Be especially careful with sweets, bakery foods, and refined "
            "carbohydrates."
        )

    if patient_data.get("BMI", 0) >= 25:
        meals["Dinner"] += (
            " Serve one plate and avoid grazing after dinner to support "
            "gradual weight management."
        )

    report = (
        f"{prediction} at {risk_level.lower()} risk is supported by a "
        "practical, liver-conscious plan tailored to the supplied "
        "health context."
    )

    if patient_data.get("BMI", 0) >= 30:
        report += (
            " Weight management is emphasized because obesity-related "
            "risk factors are present."
        )

    if (
        patient_data.get("Diabetes_History") == 1
        or patient_data.get("Glucose", 0) > 100
    ):
        report += (
            " Blood sugar control and lower-sugar choices are highlighted."
        )

    if patient_data.get("Triglycerides", 0) > 150:
        report += (
            " Triglyceride levels suggest keeping refined carbohydrates "
            "and sweets modest."
        )

    return {
        "source": "Safety-first fallback plan",
        "summary": summary,
        "meals": meals,
        "avoid": avoid,
        "report": "",
        "safety_note": (
            "This is general educational guidance, not a prescribed diet. "
            "Confirm changes with a clinician or registered dietitian, "
            "especially for diabetes, kidney disease, pregnancy, allergies, "
            "or medicines."
        ),
    }


def _prompt(result: dict, patient_data: dict | None) -> str:
    """Create the personalized prompt sent to Groq."""

    return f"""
You are a nutrition assistant for an AI-based liver health screening system.

Create a personalized general nutrition plan using the patient's actual
screening result and clinical information below.

IMPORTANT:
- Use the patient's actual values when making recommendations.
- Do not give a generic plan.
- If BMI is high, consider appropriate weight-management food choices.
- If glucose or diabetes history is elevated/present, reduce added sugar
  and refined carbohydrates.
- If triglycerides are elevated, specifically reduce sweets, sugary drinks,
  bakery foods and refined carbohydrates.
- Consider the patient's risk level when choosing the recommendations.
- Do not diagnose.
- Do not prescribe medication.
- Do not give calorie targets.
- Do not claim to treat or cure disease.
- Do not contradict clinician care.

Return ONLY the following six sections.
Do not add other sections.

Assessment
Give a short explanation based on the patient's actual screening result.

Breakfast
Give one practical personalized breakfast suggestion.

Lunch
Give one practical personalized lunch suggestion.

Dinner
Give one practical personalized dinner suggestion.

Snacks
Give one practical personalized snack suggestion.

Limit / avoid
Mention foods and habits particularly relevant to this patient.

At the end include exactly this safety statement:

This is general educational guidance and not a medical prescription.
Confirm changes with a clinician or registered dietitian, especially for
diabetes, kidney disease, pregnancy, allergies, or medicines.

Prediction context:
{json.dumps(result, default=str)}

Clinical data:
{json.dumps(patient_data or {}, default=str)}
"""



def _settings():
    """Load Groq settings securely."""

    cfg = load_config()
    llm_cfg = cfg.get("llm", {})

    # First check environment variable
    api_key = os.getenv("GROQ_API_KEY")

    # Then check Streamlit secrets
    if not api_key:
        try:
            api_key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            api_key = None

    model = llm_cfg.get(
        "model",
        "openai/gpt-oss-20b"
    )

    provider = "Groq"

    print("API Key configured:", bool(api_key))
    print("Model:", model)

    if not api_key:
        return None

    return api_key, model, provider




def _normalize_heading(line: str) -> str:
    """Normalize Markdown and numbered headings."""

    line = line.strip()

    # Remove Markdown heading markers and blockquotes
    line = re.sub(r"^\s*[#>]+\s*", "", line)

    # Remove bold and italic markers
    line = re.sub(r"[*_`]", "", line)

    # Remove numbering: 1. Breakfast, 2) Lunch, etc.
    line = re.sub(r"^\d+\s*[.)\-:]\s*", "", line)

    # Remove bullet markers
    line = re.sub(r"^\s*[-+]\s*", "", line)

    # Remove trailing punctuation
    line = line.strip().rstrip(":").strip()

    return line.lower()




def _parse_plan(content: str) -> dict | None:
    """Parse Groq response into separate diet-plan sections."""

    if not content:
        return None

    content = re.sub(
        r"```(?:markdown|text)?",
        "",
        content.strip(),
        flags=re.IGNORECASE
    ).replace("```", "").strip()

    sections = {
        "assessment": [],
        "breakfast": [],
        "lunch": [],
        "dinner": [],
        "snacks": [],
        "limit / avoid": [],
    }

    heading_map = {
        "assessment": "assessment",
        "summary": "assessment",
        "personalized assessment": "assessment",
        "breakfast": "breakfast",
        "lunch": "lunch",
        "dinner": "dinner",
        "evening meal": "dinner",
        "snacks": "snacks",
        "snack": "snacks",
        "snack options": "snacks",
        "limit / avoid": "limit / avoid",
        "limit and avoid": "limit / avoid",
        "foods to avoid": "limit / avoid",
        "foods to limit": "limit / avoid",
        "food to avoid": "limit / avoid",
        "avoid": "limit / avoid",
        "foods to limit or avoid": "limit / avoid",
    }

    current_section = None

    for raw_line in content.splitlines():
        line = raw_line.strip()

        if not line:
            continue

        heading = re.sub(r"^#+\s*", "", line)
        heading = re.sub(r"^\*\*(.*?)\*\*$", r"\1", heading)
        heading = re.sub(r"^__(.*?)__$", r"\1", heading)
        heading = re.sub(r"[*_`]", "", heading)
        heading = re.sub(r"^\d+\s*[.)\-:]\s*", "", heading)
        heading = heading.rstrip(":").strip().lower()
        heading = re.sub(r"\s+", " ", heading)

        if heading in heading_map:
            current_section = heading_map[heading]
            continue

        if line.lower().startswith(
            "this is general educational guidance"
        ):
            continue

        if current_section:
            sections[current_section].append(line)

    def join_section(key):
        return " ".join(sections[key]).strip()

    assessment = join_section("assessment")
    breakfast = join_section("breakfast")
    lunch = join_section("lunch")
    dinner = join_section("dinner")
    snacks = join_section("snacks")
    avoid = join_section("limit / avoid")

    # Require at least a meaningful assessment or meal content
    if not any([assessment, breakfast, lunch, dinner, snacks, avoid]):
        print("Groq response could not be parsed.")
        print("RAW RESPONSE:", content)
        return None

    return {
        "source": "Groq",
        "summary": assessment or "Dietary assessment unavailable.",
        "meals": {
            "Breakfast": breakfast or "Not provided.",
            "Lunch": lunch or "Not provided.",
            "Dinner": dinner or "Not provided.",
            "Snacks": snacks or "Not provided.",
        },
        "avoid": avoid or "No specific foods listed.",
        "report": "",
        "safety_note": (
            "This is general educational guidance and not a medical "
            "prescription. Confirm changes with a clinician or registered "
            "dietitian."
        ),
    }



def _llm_plan(result: dict, patient_data: dict | None):
    """Generate the diet plan using Groq."""

    settings = _settings()

    if settings is None:
        return None, "No API key configured."

    api_key, model, provider = settings

    try:
        client = Groq(api_key=api_key)

        # Prepare prompt
        prompt = _prompt(result, patient_data)

        print("\n===== GROQ PROMPT =====")
        print(prompt)
        print("=======================\n")

        # Send request to Groq
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0.35,
            max_tokens=1000,
        )

        # Get response
        content = response.choices[0].message.content

        print("\n===== RAW GROQ RESPONSE =====")
        print(repr(content))
        print("Finish reason:", response.choices[0].finish_reason)
        print("Usage:", response.usage)
        print("============================\n")

        if not content or not content.strip():
            return None, "Groq returned an empty response."

        # Parse response
        parsed = _parse_plan(content)

        if parsed is None:
            print("ERROR: Groq response could not be parsed.")
            print("Check the headings and format returned by Groq.")
            return None, "Groq response could not be parsed."

        parsed["source"] = f"{provider} · {model}"

        return parsed, None

    except Exception as e:
        import traceback
        traceback.print_exc()

        return None, f"Groq request failed: {e}"


def generate_diet_plan(
    result: dict,
    patient_data: dict | None = None
) -> dict:
    """Generate diet plan using Groq with fallback."""

    plan, status = _llm_plan(result, patient_data)

    if plan is not None:
        plan["llm_status"] = "Groq response generated successfully."
        return plan

    print("Using fallback diet plan.")
    print("Reason:", status)

    fallback = _fallback_plan(result, patient_data)
    fallback["llm_status"] = status

    return fallback

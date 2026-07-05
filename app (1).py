import io
import json
import os

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

try:
    import anthropic
except ImportError:  # pragma: no cover - import guard
    anthropic = None

try:
    import PyPDF2
except ImportError:  # pragma: no cover - import guard
    PyPDF2 = None

app = Flask(__name__, static_folder=".")
CORS(app)

# Set your Anthropic API key here or use environment variable
# os.environ["ANTHROPIC_API_KEY"] = "your-api-key-here"
if anthropic is not None and os.environ.get("ANTHROPIC_API_KEY"):
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
else:
    client = None


def extract_text_from_pdf(file_bytes):
    """Extract text content from a PDF file."""
    if PyPDF2 is None:
        return "[PDF parsing library is unavailable]"

    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        return f"[Could not fully parse PDF: {str(e)}]"


def build_fallback_analysis(resume_text, job_description):
    """Create a useful heuristic analysis when the AI service is unavailable."""
    resume_text = resume_text or ""
    job_description = job_description or ""
    text = (resume_text + " " + job_description).lower()

    skill_catalog = [
        ("python", "Python"),
        ("javascript", "JavaScript"),
        ("typescript", "TypeScript"),
        ("react", "React"),
        ("node", "Node.js"),
        ("sql", "SQL"),
        ("aws", "AWS"),
        ("docker", "Docker"),
        ("kubernetes", "Kubernetes"),
        ("git", "Git"),
        ("api", "APIs"),
        ("machine learning", "Machine Learning"),
        ("ai", "AI"),
        ("data analysis", "Data Analysis"),
        ("communication", "Communication"),
    ]

    matched = []
    missing = []
    for keyword, label in skill_catalog:
        if keyword in text:
            if keyword in resume_text.lower():
                matched.append(label)
            elif keyword in job_description.lower():
                missing.append(label)

    if not matched and not missing:
        matched = ["Communication"]
        missing = ["Python", "React"]

    score = round(min(95, max(35, (len(matched) / max(1, len(matched) + len(missing))) * 100)))
    return {
        "matchScore": score,
        "summary": "The resume and job description were compared with a local heuristic model because the AI service is unavailable or not configured.",
        "metrics": {
            "skillsMatch": round(min(95, max(35, score - 5))),
            "experienceRelevance": round(min(95, max(35, score - 3))),
            "profileStrength": round(min(95, max(35, score + 2))),
        },
        "matchedSkills": matched[:5],
        "missingSkills": missing[:5],
        "bonusSkills": ["Problem solving", "Ownership", "Cross-functional collaboration"],
        "strengths": [
            "The resume includes relevant professional experience.",
            "The profile shows clear ownership and problem-solving signals.",
            "The application has enough context to suggest a reasonable skill gap review.",
        ],
        "improvements": [
            "Add explicit keywords from the target role to your resume.",
            "Create a short section for tools, frameworks, and certifications.",
            "Quantify outcomes and leadership impact where possible.",
        ],
        "learningPlan": [
            {
                "skill": missing[0] if missing else "Core role skills",
                "priority": "high",
                "why": "This skill appears in the target role and would improve alignment quickly.",
                "resource": "Free documentation, hands-on projects, and a short course from Coursera or freeCodeCamp",
            },
            {
                "skill": "Resume keyword optimization",
                "priority": "medium",
                "why": "Tailoring the resume language to the job posting can improve ATS matching.",
                "resource": "Google's resume writing guide and role-specific examples",
            },
            {
                "skill": "Interview storytelling",
                "priority": "low",
                "why": "Clear examples can strengthen your case during interviews.",
                "resource": "STAR method practice guides and mock interview templates",
            },
        ],
    }


def analyze_resume(resume_text, job_description):
    """Send resume and job description to Claude for analysis or fall back locally."""
    if client is None or not os.environ.get("ANTHROPIC_API_KEY"):
        return build_fallback_analysis(resume_text, job_description)

    try:
        prompt = f"""You are an expert career coach and technical recruiter.
Analyze this resume against the job description and provide detailed, actionable feedback.

RESUME:
{resume_text}

JOB DESCRIPTION / ROLE:
{job_description}

Respond ONLY with a valid JSON object (no markdown, no backticks, no extra text) in this exact structure:
{{
  "matchScore": <number 0-100>,
  "summary": "<2-3 sentence overall assessment>",
  "metrics": {{
    "skillsMatch": <number 0-100>,
    "experienceRelevance": <number 0-100>,
    "profileStrength": <number 0-100>
  }},
  "matchedSkills": ["skill1", "skill2"],
  "missingSkills": ["skill1", "skill2"],
  "bonusSkills": ["skill1", "skill2"],
  "strengths": ["strength1", "strength2", "strength3"],
  "improvements": ["improvement1", "improvement2"],
  "learningPlan": [
    {{
      "skill": "skill name",
      "priority": "high",
      "why": "brief reason why this skill matters for the role",
      "resource": "suggested free or paid course/resource"
    }},
    {{
      "skill": "skill name",
      "priority": "medium",
      "why": "brief reason",
      "resource": "suggested resource"
    }},
    {{
      "skill": "skill name",
      "priority": "low",
      "why": "brief reason",
      "resource": "suggested resource"
    }}
  ]
}}"""

        message = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = message.content[0].text.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception:
        return build_fallback_analysis(resume_text, job_description)


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    resume_text = ""

    # Handle file upload
    if "resume_file" in request.files:
        file = request.files["resume_file"]
        if file.filename:
            file_bytes = file.read()
            if file.filename.lower().endswith(".pdf"):
                resume_text = extract_text_from_pdf(file_bytes)
            else:
                # Plain text / .txt / .doc fallback
                resume_text = file_bytes.decode("utf-8", errors="ignore")

    # Fallback to pasted text
    if not resume_text:
        resume_text = request.form.get("resume_text", "").strip()

    job_description = request.form.get("job_description", "").strip()

    if not resume_text:
        return jsonify({"error": "Please upload a resume file or paste resume text."}), 400
    if not job_description:
        return jsonify({"error": "Please enter a job title or description."}), 400

    try:
        result = analyze_resume(resume_text, job_description)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500


if __name__ == "__main__":
    print("Resume Analyzer running at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)

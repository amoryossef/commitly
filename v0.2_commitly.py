"""commitly v0.2 - ask the model for a JSON commit description and build the message from it."""

import json
import subprocess
import sys

from dotenv import load_dotenv
from openai import OpenAI

MODEL = "gpt-4o-mini"
ALLOWED_TYPES = ("feat", "fix", "refactor", "docs", "test", "chore", "perf")
MAX_SUBJECT_LENGTH = 72
MAX_ATTEMPTS = 2
FORMAT_WARNING = "⚠ message does not follow the format"

# Present-tense verbs that end in "ed" or "ing" and must not be mistaken for past tense or gerunds.
ALLOWED_PRESENT_VERBS = {
    "bring", "embed", "exceed", "feed", "need", "ping", "proceed",
    "seed", "shed", "shred", "sing", "speed", "spring", "string", "succeed", "wed",
}

SYSTEM_PROMPT = f"""You write git commit messages for a staged diff.
Reply with a single JSON object only, with exactly these keys:
- "type": the kind of change.
- "scope": the part of the project that changed / file name(short, lowercase, e.g. "cart").
- "subject": one short line describing the change.
- "body": a list of 1-4 short strings with details about the change.
- "breaking": true if the change breaks existing code, otherwise false.

Rules:
- "type" must be one of: {", ".join(ALLOWED_TYPES)}.
- "subject" must be in English and start with a verb in the present tense ("add", not "added").
- "subject" may be at most {MAX_SUBJECT_LENGTH} characters and must not end with a period.

Example:
{{"type": "feat", "scope": "cart", "subject": "add coupon codes to checkout", "body": ["Validate coupon codes before applying the discount"], "breaking": false}}"""


def get_staged_diff() -> str:
    result = subprocess.run(
        ["git", "diff", "--staged"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        print(result.stderr.strip(), file=sys.stderr)
        sys.exit(result.returncode)
    return result.stdout


def validate_commit_data(data) -> list[str]:
    """Return a list of rule violations; an empty list means the data is valid."""
    if not isinstance(data, dict):
        return ["The reply must be a single JSON object."]

    errors = []
    expected_keys = {"type", "scope", "subject", "body", "breaking"}
    missing = expected_keys - data.keys()
    extra = data.keys() - expected_keys
    if missing:
        errors.append(f"Missing keys: {', '.join(sorted(missing))}.")
    if extra:
        errors.append(f"Unexpected keys: {', '.join(sorted(extra))}.")

    commit_type = data.get("type")
    if commit_type not in ALLOWED_TYPES:
        errors.append(
            f'"type" is {commit_type!r} but must be one of: {", ".join(ALLOWED_TYPES)}.'
        )

    scope = data.get("scope")
    if "scope" in data and not (isinstance(scope, str) and scope.strip()):
        errors.append('"scope" must be a non-empty string.')

    subject = data.get("subject")
    if not isinstance(subject, str) or not subject.strip():
        errors.append('"subject" must be a non-empty string.')
    else:
        if not subject.isascii():
            errors.append('"subject" must be written in English.')
        if len(subject) > MAX_SUBJECT_LENGTH:
            errors.append(
                f'"subject" is {len(subject)} characters long; '
                f"the maximum is {MAX_SUBJECT_LENGTH}."
            )
        if subject.rstrip().endswith("."):
            errors.append('"subject" must not end with a period.')
        first_word = subject.split()[0].lower()
        if first_word.endswith(("ed", "ing")) and first_word not in ALLOWED_PRESENT_VERBS:
            errors.append(
                f'"subject" starts with "{first_word}"; it must start with a '
                'present-tense verb ("add", not "added" or "adding").'
            )

    body = data.get("body")
    if not isinstance(body, list) or not 1 <= len(body) <= 4:
        errors.append('"body" must be a list of 1-4 items.')
    elif not all(isinstance(item, str) and item.strip() for item in body):
        errors.append('Every item in "body" must be a non-empty string.')

    if not isinstance(data.get("breaking"), bool):
        errors.append('"breaking" must be true or false.')

    return errors


def generate_commit_data(diff: str) -> tuple[str, dict | None, list[str]]:
    """Ask the model for commit data; return the last reply, its parsed data and its rule violations."""
    client = OpenAI()  # reads OPENAI_API_KEY from the environment
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": diff},
    ]

    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = client.chat.completions.create(
            model=MODEL,
            response_format={"type": "json_object"},
            messages=messages,
        )
        reply = response.choices[0].message.content

        try:
            data = json.loads(reply)
        except json.JSONDecodeError:
            data = None
            errors = ["The reply is not valid JSON."]
        else:
            errors = validate_commit_data(data)

        if not errors or attempt == MAX_ATTEMPTS:
            return reply, data, errors

        print(f"Attempt {attempt}: the reply broke the rules, asking for a fix", file=sys.stderr)
        messages.append({"role": "assistant", "content": reply})
        messages.append({
            "role": "user",
            "content": "Your reply breaks these rules:\n"
            + "\n".join(f"- {error}" for error in errors)
            + "\nFix them and reply with the corrected JSON object only.",
        })


def build_message(data: dict) -> str:
    header = data["type"]
    if data.get("scope"):
        header += f"({data['scope']})"
    if data.get("breaking"):
        header += "!"
    header += f": {data['subject']}"

    lines = [header]
    body = data.get("body") or []
    if body:
        lines.append("")
        lines.extend(f"- {item}" for item in body)
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    load_dotenv()

    diff = get_staged_diff()
    if not diff.strip():
        print("Nothing staged — run git add first")
        return

    reply, data, errors = generate_commit_data(diff)
    if not errors:
        print(build_message(data))
        return

    print(FORMAT_WARNING, file=sys.stderr)
    for error in errors:
        print(f"- {error}", file=sys.stderr)
    try:
        print(build_message(data))
    except (KeyError, TypeError):
        print(reply)  # too broken to build a message from, show the raw reply


if __name__ == "__main__":
    main()

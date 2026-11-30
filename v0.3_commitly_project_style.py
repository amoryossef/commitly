"""commitly v0.3 - write commit messages in the style of the project it runs in.

The latest commit messages of the project are added to the prompt as style examples.
"""

import json
import subprocess
import sys

from dotenv import load_dotenv
from openai import OpenAI

MODEL = "gpt-4o-mini"
ALLOWED_TYPES = ("feat", "fix", "refactor", "docs", "test", "chore", "perf")
MAX_SUBJECT_LENGTH = 72
MAX_ATTEMPTS = 2
TEMPERATURE = 0.2  # low on purpose: a commit message should be predictable, not creative
STYLE_EXAMPLES_LIMIT = 15  # how many recent commit messages to show the model
MIN_PROJECT_COMMITS = 3  # with fewer commits than this, use FALLBACK_EXAMPLES instead
MAX_EXAMPLE_LENGTH = 600  # longer commit messages are cut so the prompt stays small
FORMAT_WARNING = "⚠ message does not follow the format"

# Present-tense verbs that end in "ed" or "ing" and must not be mistaken for past tense or gerunds.
ALLOWED_PRESENT_VERBS = {
    "bring", "embed", "exceed", "feed", "need", "ping", "proceed",
    "seed", "shed", "shred", "sing", "speed", "spring", "string", "succeed", "wed",
}

# Used as style examples when the project is too new to have a style of its own.
FALLBACK_EXAMPLES = [
    "feat(cart): add coupon codes to checkout\n\n- Validate coupon codes before applying the discount",
    "fix(auth): reject expired session tokens\n\n- Return 401 instead of refreshing a token past its expiry",
    "docs(readme): describe local setup steps",
]

BASE_SYSTEM_PROMPT = f"""You write git commit messages for a staged diff.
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
- The diff may touch several files. Read the "Changed files" summary first and describe
  the main change - usually the file with the most changed lines, not the first file in the diff.
  "scope" and "subject" must be about that main change; small side changes belong in "body" at most.

Example:
{{"type": "feat", "scope": "cart", "subject": "add coupon codes to checkout", "body": ["Validate coupon codes before applying the discount"], "breaking": false}}"""


def get_staged_diff(*options: str) -> str:
    """Return the staged diff; options such as "--stat" are passed on to git diff."""
    result = subprocess.run(
        ["git", "diff", "--staged", *options],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        print(result.stderr.strip(), file=sys.stderr)
        sys.exit(result.returncode)
    return result.stdout


def get_recent_commit_messages(limit: int = STYLE_EXAMPLES_LIMIT) -> list[str]:
    """Return the latest commit messages of the project, newest first."""
    result = subprocess.run(
        ["git", "log", "-n", str(limit), "--format=%B%x00"],  # NUL separates the messages
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:  # e.g. a repository without any commits yet
        return []
    return [message.strip() for message in result.stdout.split("\x00") if message.strip()]


def get_style_examples() -> list[str]:
    """Return the project's own commit messages, or the fallback examples for a new project."""
    messages = get_recent_commit_messages()
    if len(messages) < MIN_PROJECT_COMMITS:
        return FALLBACK_EXAMPLES
    return messages


def build_system_prompt(examples: list[str]) -> str:
    """Add the style examples to the base prompt."""
    blocks = []
    for number, example in enumerate(examples, start=1):
        if len(example) > MAX_EXAMPLE_LENGTH:
            example = example[:MAX_EXAMPLE_LENGTH].rstrip() + "..."
        blocks.append(f"Example {number}:\n{example}")

    return (
        BASE_SYSTEM_PROMPT
        + "\n\nStyle:\n"
        "Below are recent commit messages from this project. Match their style: "
        "the wording, the way scopes are named and the level of detail in the body. "
        "They only show the style - describe the staged diff, not these commits, "
        "and still reply with the JSON object and follow the rules above.\n\n"
        + "\n\n".join(blocks)
    )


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


def generate_commit_data(diff: str, system_prompt: str) -> tuple[str, dict | None, list[str]]:
    """Ask the model for commit data; return the last reply, its parsed data and its rule violations."""
    client = OpenAI()  # reads OPENAI_API_KEY from the environment
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": diff},
    ]

    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = client.chat.completions.create(
            model=MODEL,
            temperature=TEMPERATURE,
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

    system_prompt = build_system_prompt(get_style_examples())
    # The per-file summary comes first so the model sees which change is the big one.
    user_message = f"Changed files:\n{get_staged_diff('--stat')}\nDiff:\n{diff}"
    reply, data, errors = generate_commit_data(user_message, system_prompt)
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

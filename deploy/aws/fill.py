"""Fill in the placeholders in this folder's JSON files for one AWS account.

    .venv/Scripts/python.exe deploy/aws/fill.py

The first run creates values.json for you to complete; the next writes finished copies to
filled/. Both are ignored by Git. None of these values is a secret: never put a password
or an AWS key in values.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLACEHOLDERS = {
    "ACCOUNT_ID": r"\d{12}",
    "REGION": r"[a-z]{2}(-[a-z]+)+-\d",
    "BUCKET_NAME": r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]",
    "SITE_DOMAIN": r"[a-z0-9-]+(\.[a-z0-9-]+)+",
    "SUBNET_ID_1": r"subnet-[0-9a-f]+",
    "SUBNET_ID_2": r"subnet-[0-9a-f]+",
    "LAMBDA_SECURITY_GROUP_ID": r"sg-[0-9a-f]+",
    "IMAGE_TAG": r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}",
    # The website on Lambda.
    "TRIAL_DOMAIN": r"[a-z0-9-]+(\.[a-z0-9-]+)+",
    "PRIVATE_SUBNET_ID_1": r"subnet-[0-9a-f]+",
    "PRIVATE_SUBNET_ID_2": r"subnet-[0-9a-f]+",
    "WEB_SECURITY_GROUP_ID": r"sg-[0-9a-f]+",
    "WEBSITE_IMAGE_TAG": r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}",
}
FIND = re.compile(r"\b(" + "|".join(PLACEHOLDERS) + r")\b")


def templates(folder: Path = HERE) -> list[Path]:
    return sorted(path for path in [*folder.glob("*.json"), *folder.glob("policies/*.json")]
                  if path.name != "values.json")


def fill(text: str, values: dict[str, str]) -> str:
    """Replace every placeholder, refusing a value that is missing or badly formed."""

    for name in sorted(set(FIND.findall(text))):
        if not re.fullmatch(PLACEHOLDERS[name], values.get(name, "")):
            raise ValueError(name)
    return FIND.sub(lambda match: values[match[0]], text)


def main() -> int:
    source = HERE / "values.json"
    if not source.exists():
        source.write_text(json.dumps(dict.fromkeys(PLACEHOLDERS, ""), indent=2) + "\n")
        print(f"Created {source}. Fill in the values you have and run this again.")
        return 0
    values = json.loads(source.read_text(encoding="utf-8-sig"))
    for path in templates():
        name = path.relative_to(HERE)
        target = HERE / "filled" / name
        try:
            text = fill(path.read_text(encoding="utf-8"), values)
        except ValueError as missing:
            # An old copy with other values must not be mistaken for a finished one.
            target.unlink(missing_ok=True)
            print(f"not yet  {name}  ({missing} is missing or not valid in values.json)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        print(f"ready    {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

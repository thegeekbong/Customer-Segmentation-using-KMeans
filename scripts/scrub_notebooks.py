"""Replace account-specific identifiers in notebook files before publishing."""
import os
import pathlib
import re

from dotenv import load_dotenv

load_dotenv(".env")

patterns = [
    (re.compile(r"\b\d{12}\b"), "<ACCOUNT_ID>"),
    (re.compile(r"\bd-[a-z0-9]{10,}\b"), "<DOMAIN_ID>"),
    (re.compile(r"AmazonSageMaker-ExecutionRole-\d{8}T\d{6}"), "<EXECUTION_ROLE>"),
    (re.compile(r"arn:aws[0-9a-z-]*:[^\s\"']+"), "<ARN>"),
]

bucket = os.environ.get("PORTFOLIO_BUCKET")
if bucket:
    patterns.append((re.compile(re.escape(bucket)), "<YOUR_BUCKET>"))

for path in sorted(pathlib.Path("notebooks").glob("*.ipynb")):
    raw = path.read_text()
    cleaned = raw
    for pattern, placeholder in patterns:
        cleaned = pattern.sub(placeholder, cleaned)
    if cleaned != raw:
        path.write_text(cleaned)
        print("scrubbed:", path.name)
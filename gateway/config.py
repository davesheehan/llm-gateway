import json
import os
import re


def load_config(path):
    """Read JSON, filling in ${NAME} or ${NAME:-default} from the environment, so secrets stay out of the file."""
    def fill(match):
        value = os.environ.get(match[1]) or match[2]
        if not value:
            raise SystemExit(f"{path} needs the environment variable {match[1]}")
        return json.dumps(value)[1:-1]

    with open(path, encoding="utf-8") as f:
        return json.loads(re.sub(r"\$\{(\w+)(?::-([^}]*))?\}", fill, f.read()))

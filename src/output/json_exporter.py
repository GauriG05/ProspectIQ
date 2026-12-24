
import json
import re
from datetime import UTC, datetime
from pathlib import Path

OUTPUT_DIR = Path("output")


def export_to_json(
    data: dict,
    domain: str,
    output_dir: Path | None = None,
) -> str:
    """
    Save company intelligence as a formatted JSON file.
    """
    target_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    # Create a safe filename from the domain
    safe_domain = re.sub(
        r"[^a-zA-Z0-9.-]",
        "_",
        domain,
    ).replace(".", "_")

    # Add UTC timestamp to avoid overwriting previous results
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

    filename = f"{safe_domain}_{timestamp}.json"
    file_path = target_dir / filename

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return str(file_path)

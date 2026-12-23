import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from src.agent.orchestrator import enrich_company
from src.output.csv_exporter import export_batch_to_csv


async def enrich_multiple_companies(
    domains: list[str],
    export_consolidated_csv: bool = False,
) -> dict:
    """
    Process multiple company domains independently.
    A failure for one domain must not stop the others.
    """
    results = []
    successful_payloads = []

    for domain in domains:
        print("\n" + "=" * 60)
        print(f"PROCESSING: {domain}")
        print("=" * 60)

        try:
            result = await enrich_company(domain)
            successful_payloads.append(result)
            results.append({
                "domain": domain,
                "status": "success",
                "data": result,
            })
        except Exception as error:
            print(f"[FAILED] {domain}: {error}")
            results.append({
                "domain": domain,
                "status": "failed",
                "error": str(error),
            })

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_domains": len(domains),
        "successful": sum(1 for item in results if item["status"] == "success"),
        "failed": sum(1 for item in results if item["status"] == "failed"),
        "results": results,
    }

    if export_consolidated_csv and successful_payloads:
        batch_csv = export_batch_to_csv(successful_payloads, filename_prefix="batch_summary")
        summary["batch_csv"] = batch_csv
        output_dir = Path("output")
        output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        batch_json_path = output_dir / f"batch_summary_{ts}.json"
        batch_json_path.write_text(
            json.dumps(summary, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )
        summary["batch_json"] = str(batch_json_path)

    return summary


async def main():
    domains = [
        "postman.com",
        "supabase.com",
        "vapi.ai",
    ]

    batch_results = await enrich_multiple_companies(
        domains,
        export_consolidated_csv=True,
    )

    print("\n" + "=" * 60)
    print("PROSPECTIQ - BATCH PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Total domains: {batch_results['total_domains']}")
    print(f"Successful: {batch_results['successful']}")
    print(f"Failed: {batch_results['failed']}")
    if batch_results.get("batch_csv"):
        print(f"Consolidated CSV: {batch_results['batch_csv']}")
    if batch_results.get("batch_json"):
        print(f"Batch JSON summary: {batch_results['batch_json']}")


if __name__ == "__main__":
    asyncio.run(main())


import json

from src.intelligence.web_enrichment import (
    enrich_company_intelligence
)


if __name__ == "__main__":

    sample_company = {
        "company_name": "Vapi",
        "company_overview": (
            "Vapi provides infrastructure for building "
            "and deploying voice AI agents."
        ),
        "industry": "Voice AI / Conversational AI",
        "target_audience": [
            "Developers",
            "Businesses building voice AI applications"
        ],
        "leadership": [],
        "contact_points": []
    }

    result = enrich_company_intelligence(
        company_data=sample_company,
        domain="vapi.ai"
    )

    print("\nPROSPECTIQ - WEB ENRICHMENT RESULTS")
    print("=" * 60)

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )

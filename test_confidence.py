
import json

from src.quality.confidence import calculate_confidence_score


sample_company = {
    "company_name": "Postman",
    "company_overview": "Postman is an API platform.",
    "industry": None,
    "target_audience": [],
    "leadership": [
        {
            "name": "Abhinav Asthana",
            "role": "CEO and Co-founder",
            "linkedin_url": None
        }
    ],
    "contact_points": [
        "info@postman.com"
    ]
}


result = calculate_confidence_score(sample_company)

print("\nPROSPECTIQ - DATA CONFIDENCE SCORE")
print("=" * 45)

print(json.dumps(result, indent=4))

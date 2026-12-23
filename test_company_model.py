from src.models.company import CompanyIntelligence


sample_data = {
    "company_name": "Postman",
    "company_overview": "Postman is an API platform for building and using APIs. It helps engineering teams collaborate across the API lifecycle.",
    "industry": "Software",
    "target_audience": [
        "Developers",
        "Engineering teams",
    ],
    "leadership": [
        {
            "name": "Abhinav Asthana",
            "role": "CEO and Co-founder",
            "source_url": "https://www.postman.com/company/",
            "evidence": "Abhinav Asthana is CEO and Co-founder of Postman.",
            "evidence_tier": "HIGH",
            "verification_status": "verified",
        }
    ],
    "unverified_leadership_candidates": [],
    "contact_points": [],
}


company = CompanyIntelligence.model_validate(sample_data)

print("\nPROSPECTIQ - PYDANTIC VALIDATION\n")
print(company.model_dump_json(indent=4))
print("\nValidation successful!")

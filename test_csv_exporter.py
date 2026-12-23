
from src.output.csv_exporter import export_to_csv


sample_data = {
    "input_domain": "postman.com",
    "pages_attempted": 6,
    "pages_successful": 6,
    "pages_failed": 0,
    "company_intelligence": {
        "company_name": "Postman",
        "company_overview": "An API platform for building and using APIs.",
        "industry": "Software",
        "target_audience": [
            "Developers",
            "Engineering teams"
        ],
        "leadership": [
            {
                "name": "Abhinav Asthana",
                "role": "CEO and Co-founder",
                "linkedin_url": None
            }
        ],
        "contact_points": [
            "info@postman.com",
            "+1 415 796 6470"
        ]
    }
}


file_path = export_to_csv(
    data=sample_data,
    domain="postman.com"
)

print("\nCSV EXPORT SUCCESSFUL!")
print(f"File saved at: {file_path}")

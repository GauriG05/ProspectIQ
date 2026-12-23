
from src.output.json_exporter import export_to_json


sample_data = {
    "input_domain": "postman.com",
    "company_intelligence": {
        "company_name": "Postman",
        "company_overview": "An API platform.",
        "industry": "Software",
        "target_audience": ["Developers"],
        "leadership": [],
        "contact_points": []
    }
}


file_path = export_to_json(
    data=sample_data,
    domain="postman.com"
)

print("\nJSON EXPORT SUCCESSFUL!")
print(f"File saved at: {file_path}")

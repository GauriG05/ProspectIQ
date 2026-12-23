
from src.crawler.url_discovery import discover_relevant_urls


sample_links = [
    "https://www.postman.com/about-us/",
    "https://www.postman.com/company/",
    "https://www.postman.com/team/",
    "https://www.postman.com/contact/",
    "https://www.postman.com/careers/",
    "https://www.postman.com/category/artificial-intelligence/",
    "https://www.postman.com/pricing/",
    "https://www.postman.com/leadership/",
]

results = discover_relevant_urls(sample_links)

print("\nPROSPECTIQ - URL DISCOVERY RESULTS\n")

for result in results:
    print(f"URL: {result['url']}")
    print(f"Score: {result['score']}")
    print(f"Priority: {result['priority']}")
    print(f"Matched: {result['matched_keywords']}")
    print("-" * 60)

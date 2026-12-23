
import json

from src.search.tavily_search import search_company_web


if __name__ == "__main__":

    result = search_company_web(
        domain="vapi.ai",
        company_name="Vapi"
    )

    print("\nPROSPECTIQ - TAVILY SEARCH RESULTS")
    print("=" * 60)

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))


import asyncio

from src.extraction.content_extractor import extract_multiple_pages
from src.intelligence.llm_extractor import extract_company_intelligence


async def main():

    # Step 1: Extract website content
    results = await extract_multiple_pages(
        urls=[
            "https://www.postman.com/",
            "https://www.postman.com/company/about-postman/"
        ],
        max_pages=2
    )

    if not results["pages"]:
        print("No website content was extracted.")
        return

    # Step 2: Combine content from extracted pages
    combined_content = "\n\n".join(
        f"Source: {page['source_url']}\n"
        f"Title: {page['title']}\n"
        f"Content: {page['content']}"
        for page in results["pages"]
    )

    # Step 3: Send content to the LLM
    company = extract_company_intelligence(
        company_content=combined_content,
        domain="postman.com"
    )

    # Step 4: Display structured output
    print("\nPROSPECTIQ - COMPANY INTELLIGENCE\n")

    print(company.model_dump_json(indent=4))


if __name__ == "__main__":
    asyncio.run(main())

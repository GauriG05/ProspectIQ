
import asyncio

from src.extraction.content_extractor import extract_multiple_pages


async def main():

    urls = [
        "https://www.postman.com/",
        "https://www.postman.com/company/",
    ]

    results = await extract_multiple_pages(
        urls=urls,
        max_pages=5
    )

    print("\nPROSPECTIQ - CONTENT EXTRACTION RESULTS\n")

    print("Pages attempted:", results["total_pages_attempted"])
    print("Successful pages:", results["successful_pages"])
    print("Failed pages:", results["failed_pages"])

    for page in results["pages"]:

        print("\nTITLE:", page["title"])
        print("SOURCE:", page["source_url"])
        print("CHARACTERS:", page["character_count"])

        print("\nCLEANED CONTENT:")
        print(page["content"][:1000])

        print("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())

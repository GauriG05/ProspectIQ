
import asyncio
from src.crawler.browser import crawl_page


async def main():
    result = await crawl_page("https://www.postman.com")

    print("\nWEBSITE TITLE:")
    print(result["title"])

    print("\nSTATUS CODE:")
    print(result["status_code"])

    print("\nPAGE TEXT:")
    print(result["text"][:1000])

    print("\nINTERNAL LINKS:")
    for link in result["internal_links"][:10]:
        print(link)

    print("\nTOTAL INTERNAL LINKS:")
    print(result["total_internal_links"])


if __name__ == "__main__":
    asyncio.run(main())

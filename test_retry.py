
import asyncio
import logging

from src.crawler.browser import crawl_page


# Display retry warning messages
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s: %(message)s"
)


async def main():

    # Reserved invalid domain to trigger a connection failure
    test_url = "https://prospectiq-test-domain.invalid"

    print("\nPROSPECTIQ - RETRY MECHANISM TEST")
    print("-" * 40)

    try:
        await crawl_page(
            url=test_url,
            timeout=5000
        )

    except Exception as error:
        print("\n[EXPECTED FAILURE] All retry attempts exhausted.")
        print(f"Error: {error}")


if __name__ == "__main__":
    asyncio.run(main())

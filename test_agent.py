
import asyncio
import json

from src.agent.orchestrator import enrich_company


async def main():

    result = await enrich_company("postman.com")

    print("\n" + "=" * 60)
    print("PROSPECTIQ - FINAL COMPANY INTELLIGENCE")
    print("=" * 60)

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    asyncio.run(main())

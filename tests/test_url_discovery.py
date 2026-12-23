from urllib.robotparser import RobotFileParser

from src.crawler.url_discovery import (
    _parse_sitemap_xml,
    calculate_url_score,
    canonicalize_url,
    discover_relevant_urls,
    is_url_allowed_by_robots,
)


def test_canonicalize_url_strips_tracking_params_and_fragment():
    raw = "HTTPS://WWW.Postman.com/About-Us/?utm_source=x&ref=abc&tab=team#top"
    assert canonicalize_url(raw) == "https://www.postman.com/About-Us?tab=team"


def test_discover_relevant_urls_prioritization_and_exclusion():
    links = [
        "https://acme.com/login/",
        "https://acme.com/signup/",
        "https://acme.com/privacy-policy/",
        "https://acme.com/terms-of-service/",
        "https://acme.com/blog/2025/01/launch-post/",
        "https://acme.com/docs/getting-started/",
        "https://acme.com/careers/",
        "https://acme.com/contact/",
        "https://acme.com/company/leadership/",
        "https://acme.com/about-us/",
        "https://acme.com/product/",
    ]

    ranked = discover_relevant_urls(links, max_urls=10, base_domain="https://acme.com")
    urls = [item["url"] for item in ranked]

    assert "https://acme.com/company/leadership" in urls
    assert "https://acme.com/about-us" in urls
    assert "https://acme.com/contact" in urls
    assert "https://acme.com/product" in urls
    # Excluded pages must not appear
    for bad in ["login", "signup", "privacy-policy", "terms-of-service", "blog", "docs"]:
        assert all(bad not in u for u in urls)
    # Leadership should rank ahead of careers
    assert urls.index("https://acme.com/company/leadership") < urls.index("https://acme.com/careers")


def test_discover_relevant_urls_dedup_and_external_exclusion():
    links = [
        "https://www.acme.com/about/",
        "https://www.acme.com/about",
        "https://www.acme.com/about/?utm_campaign=spring",
        "https://otherdomain.com/about/",
        "https://acme.com/team/",
        "https://acme.com/assets/deck.pdf",
    ]

    ranked = discover_relevant_urls(links, max_urls=10, base_domain="acme.com")
    urls = [item["url"] for item in ranked]

    assert all("otherdomain.com" not in u for u in urls)
    assert all(not u.endswith(".pdf") for u in urls)
    # Duplicate /about variants collapsed into one
    about_matches = [u for u in urls if u.endswith("/about")]
    assert len(about_matches) == 1


def test_discover_relevant_urls_respects_max_urls():
    links = [
        "https://acme.com/about/",
        "https://acme.com/team/",
        "https://acme.com/leadership/",
        "https://acme.com/contact/",
        "https://acme.com/company/",
    ]
    ranked = discover_relevant_urls(links, max_urls=2, base_domain="acme.com")
    assert len(ranked) == 2


def test_robots_txt_awareness():
    rp = RobotFileParser()
    rp.parse(["User-agent: *", "Disallow: /company/private/"])

    assert is_url_allowed_by_robots("https://acme.com/about", rp) is True
    assert is_url_allowed_by_robots("https://acme.com/company/private/team", rp) is False

    ranked = discover_relevant_urls(
        ["https://acme.com/about", "https://acme.com/company/private/team"],
        base_domain="acme.com",
        robot_parser=rp,
    )
    assert [item["url"] for item in ranked] == ["https://acme.com/about"]


def test_parse_sitemap_xml_urlset_and_index():
    urlset = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://acme.com/about</loc></url>
      <url><loc>https://acme.com/company</loc></url>
    </urlset>"""
    pages, children = _parse_sitemap_xml(urlset)
    assert pages == ["https://acme.com/about", "https://acme.com/company"]
    assert children == []

    index = """<?xml version="1.0" encoding="UTF-8"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <sitemap><loc>https://acme.com/sitemap-pages.xml</loc></sitemap>
    </sitemapindex>"""
    pages, children = _parse_sitemap_xml(index)
    assert pages == []
    assert children == ["https://acme.com/sitemap-pages.xml"]


def test_calculate_url_score_penalizes_excluded():
    assert calculate_url_score("https://acme.com/privacy-policy")["score"] < 0
    assert calculate_url_score("https://acme.com/leadership")["priority"] == "high"

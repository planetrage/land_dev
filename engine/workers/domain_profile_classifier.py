"""
Domain profile classifier — deterministic, no LLM.

Classifies a domain into a profile type based on URL patterns, page titles,
and content signals from crawl data. The classification is injected into
prompts so the LLM has explicit context about the site type rather than
guessing from page titles alone.

Classification is conservative: if signals are ambiguous, returns "general".
"""
import re
from collections import Counter
from typing import Optional


# Domain profiles with their detection signals
PROFILES = {
    "affiliate": {
        "url_patterns": ["/reviews", "/best-", "/top-", "/comparison", "/vs-", "/alternatives"],
        "title_keywords": ["review", "best", "top", "comparison", "vs", "alternative", "bonus", "coupon", "deal"],
        "content_keywords": ["affiliate", "commission", "referral", "disclosure"],
    },
    "ecommerce": {
        "url_patterns": ["/product", "/shop", "/cart", "/checkout", "/collection", "/catalog"],
        "title_keywords": ["shop", "store", "buy", "price", "product", "cart", "order"],
        "content_keywords": ["add to cart", "buy now", "shipping", "returns"],
    },
    "saas": {
        "url_patterns": ["/pricing", "/features", "/integrations", "/api", "/docs", "/changelog"],
        "title_keywords": ["pricing", "features", "platform", "dashboard", "api", "integration"],
        "content_keywords": ["free trial", "sign up", "subscription", "enterprise"],
    },
    "blog": {
        "url_patterns": ["/blog", "/posts", "/articles", "/category", "/tag", "/author"],
        "title_keywords": ["blog", "article", "guide", "how to", "tutorial", "tips"],
        "content_keywords": [],
    },
    "local_service": {
        "url_patterns": ["/services", "/about", "/contact", "/areas-served", "/locations"],
        "title_keywords": ["service", "near me", "local", "area", "location", "appointment"],
        "content_keywords": ["call us", "free estimate", "schedule", "serving"],
    },
    "igaming": {
        "url_patterns": ["/casino", "/slots", "/bonus", "/free-spins", "/rtp", "/wagering"],
        "title_keywords": ["casino", "slots", "bonus", "rtp", "free spins", "wagering", "payout", "igaming"],
        "content_keywords": ["deposit", "no deposit", "wagering requirement", "rtp"],
    },
}

# Confidence thresholds
MIN_SIGNAL_SCORE = 2  # Minimum combined signal score to classify

# Stopwords for product term extraction — common English + generic web terms
_CONTEXT_STOPWORDS = frozenset({
    # Common English
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "her",
    "was", "one", "our", "out", "has", "have", "had", "been", "will", "more",
    "when", "who", "did", "get", "its", "let", "say", "she", "too", "use",
    "how", "man", "day", "may", "way", "than", "them", "with", "from",
    "this", "that", "what", "your", "which", "their", "about", "would",
    "there", "each", "make", "like", "just", "over", "such", "also", "into",
    "most", "other", "some", "very", "after", "should", "being", "does",
    "these", "those", "could", "where", "here", "only",
    # Web-generic (page types, navigation)
    "home", "page", "site", "website", "web", "online", "click", "read",
    "learn", "view", "see", "new", "free", "best", "top", "now", "today",
    "menu", "navigation", "footer", "header", "sidebar", "main", "search",
    "login", "sign", "log", "account", "profile", "settings", "welcome",
    "contact", "privacy", "policy", "terms", "conditions", "cookie",
    "shop", "store", "cart", "checkout", "order", "buy", "price",
    # Product modifiers (describe variants, not what the business sells)
    "deluxe", "premium", "standard", "basic", "pro", "plus", "lite",
    "mini", "max", "ultra", "classic", "model", "edition", "series",
    "sale", "owned", "pre", "browse", "portable", "used", "refurbished",
})

# URL path segments that indicate structure, not product type
_URL_NOISE = frozenset({
    "product", "products", "shop", "store", "cart", "checkout", "collection",
    "collections", "category", "categories", "tag", "tags", "page", "pages",
    "blog", "post", "posts", "article", "articles", "review", "reviews",
    "services", "about", "contact", "faq", "help", "index", "default",
})

# Service terms → canonical form.  Used to detect service offerings from
# URL segments and page titles so they can be separated from the primary
# product in the description.
_SERVICE_TERMS = {
    "cleaning": "cleaning", "cleanings": "cleaning", "clean": "cleaning",
    "repair": "repair", "repairs": "repair", "repairing": "repair",
    "maintenance": "maintenance",
    "installation": "installation", "install": "installation",
    "consultation": "consultation", "consult": "consultation",
    "restoration": "restoration", "restore": "restoration",
    "inspection": "inspection", "inspect": "inspection",
    "delivery": "delivery", "deliveries": "delivery",
    "removal": "removal",
    "setup": "setup",
    "assembly": "assembly",
    "relocation": "relocation",
}


def _find_primary_term(page_samples: list, domain_base: str) -> str:
    """Find the dominant product/subject term from page titles, H1s, and URLs.

    Prefers bigrams (e.g., "hot tub") over unigrams (e.g., "tub") because
    they're more descriptive. Filters out domain-name noise and stopwords.

    Args:
        page_samples: Crawl page dicts with url, title, h1_text fields.
        domain_base: Lowercased domain name without TLD, for noise filtering.

    Returns:
        The best product term (e.g., "hot tub") or "".
    """
    all_words = []
    bigram_source = []

    for page in page_samples:
        if not isinstance(page, dict):
            continue

        # Titles and H1s → words + bigram candidates
        for field in ("title", "h1_text"):
            text = page.get(field, "")
            if not text:
                continue
            words = [w for w in re.findall(r"[a-z]{3,}", text.lower())
                     if w not in _CONTEXT_STOPWORDS]
            all_words.extend(words)
            bigram_source.append(words)

        # URL path segments → words only (too fragmented for bigrams)
        url = page.get("url", "").split("?")[0].split("#")[0]
        for seg in url.strip("/").split("/"):
            seg_text = seg.replace("-", " ").replace("_", " ").lower()
            words = [w for w in re.findall(r"[a-z]{3,}", seg_text)
                     if w not in _CONTEXT_STOPWORDS and w not in _URL_NOISE]
            all_words.extend(words)

    if not all_words:
        return ""

    word_freq = Counter(all_words)

    bigram_freq = Counter()
    for words in bigram_source:
        for i in range(len(words) - 1):
            bigram_freq[f"{words[i]} {words[i + 1]}"] += 1

    # Prefer bigrams — more descriptive ("hot tub" > "tub")
    for bigram, count in bigram_freq.most_common(5):
        if count >= 2:
            bwords = bigram.split()
            if domain_base and all(w in domain_base for w in bwords):
                continue
            return bigram

    # Fall back to unigrams
    for word, count in word_freq.most_common(5):
        if count >= 2:
            if domain_base and word in domain_base:
                continue
            return word

    return ""


def _find_service_terms(page_samples: list, primary_words: set,
                        domain_base: str) -> list:
    """Extract service offerings from URL segments and page titles.

    Scans every page's URL and title/H1 for recognized service terms
    (cleaning, repair, maintenance, etc.), maps them to canonical forms,
    and filters out anything that overlaps with the primary product term.

    Args:
        page_samples: Crawl page dicts.
        primary_words: Set of words in the primary product term (for dedup).
        domain_base: Lowercased domain name without TLD.

    Returns:
        Sorted list of canonical service names (e.g., ["cleaning", "repair"]).
    """
    services = set()

    for page in page_samples:
        if not isinstance(page, dict):
            continue

        # Check URL segments
        url = page.get("url", "").lower().split("?")[0]
        for seg in url.strip("/").split("/"):
            for word in seg.replace("-", " ").replace("_", " ").split():
                canonical = _SERVICE_TERMS.get(word)
                if canonical and canonical not in primary_words:
                    services.add(canonical)

        # Check title and H1
        for field in ("title", "h1_text"):
            text = page.get(field, "")
            if not text:
                continue
            for word in re.findall(r"[a-z]{3,}", text.lower()):
                canonical = _SERVICE_TERMS.get(word)
                if canonical and canonical not in primary_words:
                    services.add(canonical)

    return sorted(services)


def _extract_product_context(page_samples: list, domain: str = "") -> dict:
    """Extract structured product/service context from crawl data.

    Instead of concatenating keyword fragments, this function:
    1. Finds the dominant product term across all pages (bigram preferred)
    2. Separately identifies service offerings from URL/title signals
    3. Returns structured context for coherent description synthesis

    Deterministic — no LLM.

    Args:
        page_samples: List of page sample dicts from crawl.
        domain: Domain name, used to filter out business-name noise.

    Returns:
        Dict with 'primary' (str) and 'services' (list[str]),
        or empty dict if insufficient data.
    """
    if not page_samples:
        return {}

    domain_base = ""
    if domain:
        domain_base = domain.lower().split(".")[0].replace("-", "")

    primary = _find_primary_term(page_samples, domain_base)
    if not primary:
        return {}

    primary_words = set(primary.split())
    services = _find_service_terms(page_samples, primary_words, domain_base)

    return {"primary": primary, "services": services}


def classify_domain(page_samples: list, domain: str = "") -> dict:
    """
    Classify a domain's profile from crawl data.

    Args:
        page_samples: List of page sample dicts from crawl config.
        domain: The domain name (used for tiebreaking only).

    Returns:
        Dict with:
            profile: str — classified profile type
            confidence: str — "high", "medium", or "low"
            signals: list — detected signals supporting the classification
            description: str — one-line summary for prompt injection
    """
    if not page_samples:
        return _make_result("general", "low", [], "Insufficient data for classification")

    urls = [p.get("url", "") for p in page_samples if isinstance(p, dict)]
    titles = [p.get("title", "") for p in page_samples if isinstance(p, dict) and p.get("title")]
    all_title_text = " ".join(titles).lower()

    scores = {}
    signals = {}

    for profile, config in PROFILES.items():
        score = 0
        profile_signals = []

        # URL pattern matching (strongest signal)
        for pattern in config["url_patterns"]:
            matching = [u for u in urls if pattern in u.lower()]
            if matching:
                score += len(matching)
                profile_signals.append(f"URL pattern '{pattern}' matched {len(matching)} page(s)")

        # Title keyword matching
        for keyword in config["title_keywords"]:
            if keyword in all_title_text:
                score += 1
                profile_signals.append(f"Title keyword '{keyword}' found")

        # Content keyword matching (weaker signal)
        for keyword in config.get("content_keywords", []):
            if keyword in all_title_text:
                score += 0.5
                profile_signals.append(f"Content signal '{keyword}' found")

        scores[profile] = score
        signals[profile] = profile_signals

    # Find winner
    if not scores:
        return _make_result("general", "low", [], "No classification signals detected")

    best_profile = max(scores, key=scores.get)
    best_score = scores[best_profile]

    if best_score < MIN_SIGNAL_SCORE:
        return _make_result("general", "low", [], "Signals too weak for confident classification")

    # Determine confidence
    sorted_scores = sorted(scores.values(), reverse=True)
    if len(sorted_scores) >= 2 and sorted_scores[0] > 0:
        gap = sorted_scores[0] - sorted_scores[1]
        if gap >= 3:
            confidence = "high"
        elif gap >= 1:
            confidence = "medium"
        else:
            confidence = "low"
    else:
        confidence = "medium"

    product_context = _extract_product_context(page_samples, domain)
    description = _profile_description(best_profile, domain, product_context)
    return _make_result(best_profile, confidence, signals[best_profile], description)


def _make_result(profile: str, confidence: str, signals: list, description: str) -> dict:
    return {
        "profile": profile,
        "confidence": confidence,
        "signals": signals,
        "description": description,
    }


def _join_list(items: list) -> str:
    """Join a list into natural English: 'a', 'a and b', 'a, b, and c'."""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _profile_description(profile: str, domain: str,
                         product_context: Optional[dict] = None) -> str:
    """Build a coherent one-line description from structured product context.

    When product_context is available, synthesizes a description like:
        "example.com is an e-commerce site specializing in hot tubs,
         with services including cleaning and repair"

    When product_context is empty, falls back to generic profile description.

    Args:
        profile: Classified profile type (e.g., "ecommerce").
        domain: The domain name.
        product_context: Dict with 'primary' (str) and 'services' (list[str])
            from _extract_product_context(), or None.
    """
    if product_context and product_context.get("primary"):
        primary = product_context["primary"]
        services = product_context.get("services", [])

        service_suffix = ""
        if services:
            service_suffix = f", with services including {_join_list(services)}"

        # Profile-specific verb + structure
        templates = {
            "ecommerce": f"{domain} is an e-commerce site specializing in {primary}{service_suffix}",
            "affiliate": f"{domain} is an affiliate/review site covering {primary}{service_suffix}",
            "saas": f"{domain} is a SaaS platform for {primary}{service_suffix}",
            "blog": f"{domain} is a content/blog site covering {primary}{service_suffix}",
            "local_service": f"{domain} is a local service business specializing in {primary}{service_suffix}",
            "igaming": f"{domain} is an iGaming/casino site covering {primary}{service_suffix}",
            "general": f"{domain} is a site specializing in {primary}{service_suffix}",
        }
        return templates.get(profile, templates["general"])

    # Fallback: no product context extracted
    descriptions = {
        "affiliate": f"{domain} is an affiliate/review site — revenue depends on referral conversions, not direct sales",
        "ecommerce": f"{domain} is an e-commerce site — SEO value is tied to product discoverability and purchase intent",
        "saas": f"{domain} is a SaaS platform — SEO serves lead generation through feature/comparison content",
        "blog": f"{domain} is a content/blog site — SEO value is tied to informational intent capture",
        "local_service": f"{domain} is a local service business — SEO serves geographic lead generation",
        "igaming": f"{domain} is an iGaming/casino affiliate site — SEO drives high-value gambling-related traffic",
        "general": f"{domain} — general site, no strong vertical classification detected",
    }
    return descriptions.get(profile, descriptions["general"])


def build_classification_context(classification: dict) -> str:
    """
    Build a prompt-injectable context block from a classification result.

    Args:
        classification: Result dict from classify_domain().

    Returns:
        Formatted string for prompt injection. Empty string if general/low confidence.
    """
    profile = classification.get("profile", "general")
    confidence = classification.get("confidence", "low")
    description = classification.get("description", "")

    if profile == "general" or confidence == "low":
        return ""

    lines = [
        "DOMAIN CLASSIFICATION:",
        f"  Profile: {profile} (confidence: {confidence})",
        f"  {description}",
        "",
        "IMPORTANT: Tailor your analysis to this site type.",
        "  - Use industry-appropriate benchmarks and terminology",
        "  - Focus recommendations on what moves the needle for this type of business",
        "  - Do not suggest strategies incompatible with the business model",
    ]

    return "\n".join(lines)

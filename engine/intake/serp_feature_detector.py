"""
serp_feature_detector.py

Detects SERP features from SearXNG search results.

Analyzes raw SearXNG JSON responses to identify which SERP features
are present for target queries: featured snippets, local packs,
People Also Ask blocks, video carousels, and knowledge panels.

Also determines whether the target site owns any detected features.

Pure functions: SearXNG response → SerpFeatureReport dict.
No I/O beyond what the caller provides. Deterministic detection
via pattern matching against result structure and content signals.
"""

import re

# ---------------------------------------------------------------------------
# SERP Feature Detection Patterns
# ---------------------------------------------------------------------------

# Domains strongly associated with video content (video carousel signal)
VIDEO_DOMAINS = frozenset({
    "youtube.com", "youtu.be", "vimeo.com", "dailymotion.com",
    "tiktok.com", "twitch.tv", "wistia.com",
})

# Domains associated with local/map listings
LOCAL_DOMAINS = frozenset({
    "google.com/maps", "maps.google.com", "yelp.com",
    "tripadvisor.com", "yellowpages.com", "mapquest.com",
    "foursquare.com", "bbb.org",
})

# Knowledge panel source domains
KNOWLEDGE_DOMAINS = frozenset({
    "wikipedia.org", "wikidata.org", "britannica.com",
    "crunchbase.com",
})

# PAA trigger phrases in titles/snippets
PAA_PATTERNS = [
    re.compile(r"\bwhat\s+is\b", re.IGNORECASE),
    re.compile(r"\bhow\s+(to|do|does|can|much)\b", re.IGNORECASE),
    re.compile(r"\bwhy\s+(is|do|does|are)\b", re.IGNORECASE),
    re.compile(r"\bwhen\s+(is|do|does|should)\b", re.IGNORECASE),
    re.compile(r"\bis\s+it\s+(safe|worth|better|possible)\b", re.IGNORECASE),
]

# Featured snippet structural signals in result content
SNIPPET_SIGNALS = [
    re.compile(r"^\d+[\.\)]\s", re.MULTILINE),       # Numbered list
    re.compile(r"^[\u2022\-\*]\s", re.MULTILINE),     # Bullet list
    re.compile(r"\bstep\s+\d+\b", re.IGNORECASE),     # Step-by-step
    re.compile(r"\bdefinition\b", re.IGNORECASE),      # Definition box
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_domain(url: str) -> str:
    """Extract bare domain from URL, stripping www."""
    if not url or not isinstance(url, str):
        return ""
    # Strip scheme
    for prefix in ("https://", "http://"):
        if url.startswith(prefix):
            url = url[len(prefix):]
            break
    # Strip www
    if url.startswith("www."):
        url = url[4:]
    # Take domain part
    return url.split("/")[0].lower().strip()


def _domain_matches(url: str, domain_set: frozenset) -> bool:
    """Check if URL's domain matches any in the set."""
    domain = _extract_domain(url)
    if domain in domain_set:
        return True
    # Check partial matches for subdomains
    for d in domain_set:
        if domain.endswith("." + d) or domain == d:
            return True
    return False


def _is_target_url(url: str, target_domain: str) -> bool:
    """Check if a URL belongs to the target domain."""
    if not url or not target_domain:
        return False
    domain = _extract_domain(url)
    target = _extract_domain(target_domain)
    return domain == target


# ---------------------------------------------------------------------------
# Individual Feature Detectors
# ---------------------------------------------------------------------------


def detect_featured_snippet(results: list, target_domain: str = "") -> dict:
    """
    Detect featured snippet signals from search results.

    Featured snippets typically appear as position 0/1 results with
    structured content (lists, definitions, direct answers).

    Args:
        results: List of SearXNG result dicts.
        target_domain: Domain to check ownership against.

    Returns:
        Feature dict with detected, owned_by_target, evidence.
    """
    if not results or len(results) < 1:
        return {"detected": False, "owned_by_target": False, "evidence": []}

    evidence = []
    detected = False
    owned = False

    # Check first 2 results for snippet-like patterns
    for result in results[:2]:
        if not isinstance(result, dict):
            continue
        content = result.get("content", "") or result.get("snippet", "") or ""
        title = result.get("title", "") or ""
        url = result.get("url", "")

        snippet_score = 0
        for pattern in SNIPPET_SIGNALS:
            if pattern.search(content):
                snippet_score += 1

        # Long direct-answer content in position 1 is a snippet signal
        if len(content) > 200:
            snippet_score += 1

        if snippet_score >= 2:
            detected = True
            evidence.append(f"Snippet signals in result: {title[:60]}")
            if _is_target_url(url, target_domain):
                owned = True
                evidence.append("Target site owns featured snippet position")

    return {"detected": detected, "owned_by_target": owned, "evidence": evidence}


def detect_local_pack(results: list, target_domain: str = "") -> dict:
    """
    Detect local pack / map results from search results.

    Args:
        results: List of SearXNG result dicts.
        target_domain: Domain to check ownership against.

    Returns:
        Feature dict with detected, owned_by_target, evidence.
    """
    evidence = []
    detected = False
    owned = False
    local_count = 0

    for result in results:
        if not isinstance(result, dict):
            continue
        url = result.get("url", "") or ""
        content = result.get("content", "") or ""
        title = result.get("title", "") or ""
        engines = result.get("engines", [])

        is_local = False

        # Check for map/local domains
        if _domain_matches(url, LOCAL_DOMAINS):
            is_local = True

        # Check for local-intent signals in content
        local_patterns = [
            re.compile(r"\b\d{3}[\-\.\s]\d{3}[\-\.\s]\d{4}\b"),  # Phone
            re.compile(r"\bdirections\b", re.IGNORECASE),
            re.compile(r"\bopen\s+(now|hours|until)\b", re.IGNORECASE),
            re.compile(r"\brating[s]?\s*[\d\.]+\b", re.IGNORECASE),
        ]
        for pat in local_patterns:
            if pat.search(content) or pat.search(title):
                is_local = True
                break

        # SearXNG may tag results with map engines
        if isinstance(engines, list) and any(
            e in ("google maps", "openstreetmap", "apple maps")
            for e in engines
        ):
            is_local = True

        if is_local:
            local_count += 1
            if _is_target_url(url, target_domain):
                owned = True

    if local_count >= 2:
        detected = True
        evidence.append(f"{local_count} local/map results detected")
        if owned:
            evidence.append("Target site appears in local results")

    return {"detected": detected, "owned_by_target": owned, "evidence": evidence}


def detect_paa(results: list, _target_domain: str = "") -> dict:
    """
    Detect People Also Ask (PAA) block signals.

    PAA blocks appear when SERPs have question-intent results.
    Since SearXNG doesn't directly expose PAA, we detect the
    signal: multiple question-phrased titles in results.

    Args:
        results: List of SearXNG result dicts.
        _target_domain: Unused (PAA isn't site-ownable).

    Returns:
        Feature dict with detected, questions found, evidence.
    """
    questions = []

    for result in results:
        if not isinstance(result, dict):
            continue
        title = result.get("title", "") or ""

        for pattern in PAA_PATTERNS:
            if pattern.search(title):
                questions.append(title.strip())
                break

    detected = len(questions) >= 3
    evidence = []
    if detected:
        evidence.append(f"{len(questions)} question-format results suggest PAA block")
        for q in questions[:3]:
            evidence.append(f"  Q: {q[:80]}")

    return {
        "detected": detected,
        "owned_by_target": False,
        "questions_found": questions[:5],
        "evidence": evidence,
    }


def detect_video_carousel(results: list, target_domain: str = "") -> dict:
    """
    Detect video carousel signals from search results.

    Args:
        results: List of SearXNG result dicts.
        target_domain: Domain to check ownership against.

    Returns:
        Feature dict with detected, owned_by_target, evidence.
    """
    evidence = []
    video_count = 0
    owned = False

    for result in results:
        if not isinstance(result, dict):
            continue
        url = result.get("url", "") or ""
        template = result.get("template", "") or ""
        category = result.get("category", "") or ""

        is_video = False

        if _domain_matches(url, VIDEO_DOMAINS):
            is_video = True
        if "video" in template.lower() or "video" in category.lower():
            is_video = True

        if is_video:
            video_count += 1
            if _is_target_url(url, target_domain):
                owned = True

    detected = video_count >= 2
    if detected:
        evidence.append(f"{video_count} video results detected (carousel likely)")
        if owned:
            evidence.append("Target site has video in results")

    return {"detected": detected, "owned_by_target": owned, "evidence": evidence}


def detect_knowledge_panel(
    results: list, infoboxes: list = None, target_domain: str = "",
) -> dict:
    """
    Detect knowledge panel signals.

    SearXNG surfaces knowledge panels via the infoboxes field.
    Also detects Wikipedia/knowledge-source results in top positions.

    Args:
        results: List of SearXNG result dicts.
        infoboxes: SearXNG infoboxes list (direct knowledge panel data).
        target_domain: Domain to check ownership against.

    Returns:
        Feature dict with detected, owned_by_target, evidence.
    """
    evidence = []
    detected = False
    owned = False

    # Direct infobox detection (SearXNG exposes these explicitly)
    if infoboxes and isinstance(infoboxes, list) and len(infoboxes) > 0:
        detected = True
        for box in infoboxes[:2]:
            if isinstance(box, dict):
                title = box.get("infobox", "") or box.get("title", "")
                engine = box.get("engine", "")
                if title:
                    evidence.append(f"Knowledge panel: {title[:60]} (via {engine})")
                # Check if infobox URLs reference target
                urls = box.get("urls", [])
                if isinstance(urls, list):
                    for url_entry in urls:
                        url = url_entry.get("url", "") if isinstance(url_entry, dict) else ""
                        if _is_target_url(url, target_domain):
                            owned = True

    # Fallback: knowledge source domains in top 3
    if not detected:
        for result in results[:3]:
            if not isinstance(result, dict):
                continue
            url = result.get("url", "") or ""
            if _domain_matches(url, KNOWLEDGE_DOMAINS):
                detected = True
                evidence.append(f"Knowledge source in top results: {_extract_domain(url)}")
                break

    if owned:
        evidence.append("Target site referenced in knowledge panel")

    return {"detected": detected, "owned_by_target": owned, "evidence": evidence}


# ---------------------------------------------------------------------------
# Aggregate Detector
# ---------------------------------------------------------------------------


def detect_serp_features(
    raw_response: dict,
    target_domain: str = "",
) -> dict:
    """
    Detect all SERP features from a SearXNG response.

    Args:
        raw_response: Raw SearXNG JSON response dict containing
            'results', optionally 'infoboxes', 'answers', 'suggestions'.
        target_domain: Domain to check ownership against.

    Returns:
        Dict with feature detection results for each feature type,
        plus summary counts.
    """
    if not isinstance(raw_response, dict):
        return _empty_report()

    results = raw_response.get("results", [])
    if not isinstance(results, list):
        results = []

    infoboxes = raw_response.get("infoboxes", [])
    answers = raw_response.get("answers", [])
    suggestions = raw_response.get("suggestions", [])

    features = {
        "featured_snippet": detect_featured_snippet(results, target_domain),
        "local_pack": detect_local_pack(results, target_domain),
        "people_also_ask": detect_paa(results, target_domain),
        "video_carousel": detect_video_carousel(results, target_domain),
        "knowledge_panel": detect_knowledge_panel(results, infoboxes, target_domain),
    }

    # Count detected and owned
    detected_count = sum(1 for f in features.values() if f.get("detected"))
    owned_count = sum(1 for f in features.values() if f.get("owned_by_target"))

    # Direct answers from SearXNG (bonus intelligence)
    direct_answers = []
    if isinstance(answers, list):
        for ans in answers:
            if isinstance(ans, str) and ans.strip():
                direct_answers.append(ans.strip())
            elif isinstance(ans, dict):
                direct_answers.append(ans.get("answer", str(ans)))

    return {
        "features": features,
        "summary": {
            "features_detected": detected_count,
            "features_owned_by_target": owned_count,
            "feature_names_detected": [
                name for name, f in features.items() if f.get("detected")
            ],
            "feature_names_owned": [
                name for name, f in features.items() if f.get("owned_by_target")
            ],
        },
        "direct_answers": direct_answers,
        "suggestions": suggestions if isinstance(suggestions, list) else [],
    }


def detect_serp_features_multi(
    query_responses: dict,
    target_domain: str = "",
) -> dict:
    """
    Detect SERP features across multiple queries.

    Args:
        query_responses: Dict mapping query_name -> raw SearXNG response.
        target_domain: Domain to check ownership against.

    Returns:
        Dict with per-query results and aggregate summary.
    """
    per_query = {}
    all_detected = set()
    all_owned = set()

    for query_name, response in query_responses.items():
        if not isinstance(response, dict):
            continue
        result = detect_serp_features(response, target_domain)
        per_query[query_name] = result
        all_detected.update(result["summary"]["feature_names_detected"])
        all_owned.update(result["summary"]["feature_names_owned"])

    return {
        "per_query": per_query,
        "aggregate": {
            "all_features_detected": sorted(all_detected),
            "all_features_owned": sorted(all_owned),
            "total_unique_features": len(all_detected),
            "total_owned_features": len(all_owned),
            "queries_analyzed": len(per_query),
        },
    }


def _empty_report() -> dict:
    """Return an empty SERP feature report."""
    return {
        "features": {
            "featured_snippet": {"detected": False, "owned_by_target": False, "evidence": []},
            "local_pack": {"detected": False, "owned_by_target": False, "evidence": []},
            "people_also_ask": {"detected": False, "owned_by_target": False, "questions_found": [], "evidence": []},
            "video_carousel": {"detected": False, "owned_by_target": False, "evidence": []},
            "knowledge_panel": {"detected": False, "owned_by_target": False, "evidence": []},
        },
        "summary": {
            "features_detected": 0,
            "features_owned_by_target": 0,
            "feature_names_detected": [],
            "feature_names_owned": [],
        },
        "direct_answers": [],
        "suggestions": [],
    }

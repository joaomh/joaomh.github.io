#!/usr/bin/env python3
"""Update Google Scholar numbers in index.html (run by GitHub Actions)."""
import difflib
import os
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

SCHOLAR_ID = os.getenv("SCHOLAR_ID", "bXATl38AAAAJ")
HTML_FILE = Path(os.getenv("HTML_FILE", "index.html"))
MATCH_THRESHOLD = 0.80  # title similarity needed to accept a match

# span id in index.html  ->  title as it appears on Google Scholar
ARTICLES = {
    "cit-sex-det": "Biological Sex Determination in Cadavers Using Deep Learning Algorithms from Computed Tomography Images of Pelvis and Skull",
    "cit-wasps": "Automated identification of Ichneumonoidea wasps via YOLO-based deep learning: Integrating HiresCam for Explainable AI",
    "cit-dapwh": "Descriptor: Parasitoid Wasps and Associated Hymenoptera Dataset (DAPWH)",
    "cit-soybean": "A Leaf-Level Dataset for Soybean-Cotton Detection and Segmentation",
    "cit-dissertation": "Deep learning-based computer vision techniques for automated identification of Ichneumonoidea and other Hymenoptera insects",
    "cit-scaling": "The impact of feature scaling in machine learning: Effects on regression and classification tasks",
    "cit-manometry": "A Synthetic Dataset for Manometry Recognition in Robotic Applications",
    "cit-breast-cancer": "Breast Cancer Classification Using Gradient Boosting Algorithms Focusing on Reducing the False Negative and SHAP for Explainability",
    "cit-tcc": "Um estudo sobre algoritmos de Boosting e a otimização de hiperparâmetros utilizando optuna",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

SUBTITLE = re.compile(
    r"\d+\+? citations(\s*&middot;\s*)h-index: \d+(\s*&middot;\s*)i10-index: \d+"
)


def num(text):
    m = re.search(r"\d+", text or "")
    return int(m.group()) if m else 0


# ---------- fetching ----------
def parse_scholar_html(page):
    soup = BeautifulSoup(page, "html.parser")
    cells = [num(td.get_text()) for td in soup.select("#gsc_rsb_st td.gsc_rsb_std")]
    if len(cells) < 6:
        raise RuntimeError("stats table not found in Scholar page")
    articles = []
    for row in soup.select("tr.gsc_a_tr"):
        title = row.select_one("a.gsc_a_at").get_text(strip=True)
        cites = num(row.select_one("td.gsc_a_c").get_text())
        articles.append((title, cites))
    return {
        "citations": cells[0],
        "h_index": cells[2],
        "i10_index": cells[4],
        "articles": articles,
    }


def fetch_scholar():
    params = {"user": SCHOLAR_ID, "hl": "en", "cstart": 0, "pagesize": 100}
    last = None
    for attempt in range(1, 4):
        try:
            r = requests.get(
                "https://scholar.google.com/citations",
                params=params, headers=HEADERS, timeout=30,
            )
            if r.status_code == 200 and "gsc_a_tr" in r.text:
                return parse_scholar_html(r.text)
            last = f"HTTP {r.status_code} (blocked or captcha?)"
        except requests.RequestException as e:
            last = str(e)
        time.sleep(5 * attempt)
    raise RuntimeError(f"Scholar scraping failed: {last}")


def fetch_serpapi(key):
    r = requests.get(
        "https://serpapi.com/search.json",
        params={
            "engine": "google_scholar_author",
            "author_id": SCHOLAR_ID,
            "hl": "en",
            "num": 100,
            "api_key": key,
        },
        timeout=60,
    )
    r.raise_for_status()
    j = r.json()
    table = j["cited_by"]["table"]
    return {
        "citations": table[0]["citations"]["all"],
        "h_index": table[1]["h_index"]["all"],
        "i10_index": table[2]["i10_index"]["all"],
        "articles": [
            (a["title"], (a.get("cited_by") or {}).get("value") or 0)
            for a in j["articles"]
        ],
    }


# ---------- html update ----------
def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def find_citations(target, articles):
    best, best_score = None, 0.0
    for title, cites in articles:
        score = difflib.SequenceMatcher(None, norm(target), norm(title)).ratio()
        if score > best_score:
            best, best_score = cites, score
    return best if best_score >= MATCH_THRESHOLD else None


def set_counter(html, el_id, value):
    """Hero counters: update data-target and the visible number."""
    pat = re.compile(
        rf'(<span id="{re.escape(el_id)}"[^>]*\bdata-target=")\d+(")([^>]*>)\d+(</span>)'
    )
    return pat.subn(lambda m: f"{m[1]}{value}{m[2]}{m[3]}{value}{m[4]}", html)


def set_text(html, el_id, value):
    pat = re.compile(rf'(<span id="{re.escape(el_id)}"[^>]*>)\d+(</span>)')
    return pat.subn(lambda m: f"{m[1]}{value}{m[2]}", html)


def main():
    data, errors = None, []
    try:
        data = fetch_scholar()
    except Exception as e:
        errors.append(str(e))

    key = os.getenv("SERPAPI_KEY")
    if data is None and key:
        try:
            data = fetch_serpapi(key)
        except Exception as e:
            errors.append(f"SerpApi: {e}")

    # never overwrite the site with bad data
    if data is None or not data["articles"] or data["citations"] == 0:
        sys.exit("Could not fetch valid Scholar data: " + " | ".join(errors))

    original = HTML_FILE.read_bytes().decode("utf-8")  # keeps line endings
    html = original

    html, n = set_counter(html, "total-citations", data["citations"])
    print(f"total-citations -> {data['citations']} ({n} match)")
    html, n = set_counter(html, "total-publications", len(data["articles"]))
    print(f"total-publications -> {len(data['articles'])} ({n} match)")

    html, n = SUBTITLE.subn(
        lambda m: (
            f"{data['citations']}+ citations{m[1]}h-index: {data['h_index']}"
            f"{m[2]}i10-index: {data['i10_index']}"
        ),
        html,
    )
    print(f"subtitle updated ({n} match)")

    for el_id, title in ARTICLES.items():
        value = find_citations(title, data["articles"])
        if value is None:
            print(f"WARNING: no Scholar match for {el_id}, keeping old value")
            continue
        html, n = set_text(html, el_id, value)
        print(f"{el_id} -> {value}" + ("" if n else "  (id not found in HTML!)"))

    if html != original:
        HTML_FILE.write_bytes(html.encode("utf-8"))
        print("index.html updated")
    else:
        print("No changes")


if __name__ == "__main__":
    main()

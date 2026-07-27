"""
Data acquisition layer (Sec 3.4 of the interim report).

Real-world usage
-----------------
Because PhishTank only distributes *phishing* URLs, a benign source is
required too. Place whichever of the following files you have into
`data/raw/` (any subset is fine -- this script merges what it finds):

    phishtank.csv        columns: url  (download from https://phishtank.org/)
    openphish.txt        one URL per line (https://openphish.com/)
    tranco_benign.csv    columns: rank,domain (https://tranco-list.eu/)
    uci_phishing.csv     the UCI "Phishing Websites" benchmark (optional,
                          used later for cross-dataset generalisation tests)

Run:
    python src/data/download_data.py            # merge whatever is present
    python src/data/download_data.py --make-sample   # also create a small
                                                       # synthetic dataset so
                                                       # the pipeline can be
                                                       # smoke-tested with no
                                                       # external downloads
"""
from __future__ import annotations

import argparse
import csv
import random
import string
import re
from html import unescape
from urllib.request import Request, urlopen
from pathlib import Path

import pandas as pd

from src.utils.config import load_config, path_for
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("download_data")

PHISHTANK_LIST_URL = "https://phishtank.org/phish_search.php?verified=u&active=y"
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"

SUSPICIOUS_WORDS = [
    "login", "verify", "secure", "account", "update", "bank", "confirm",
    "signin", "webscr", "ebayisapi", "paypal", "billing", "suspend",
]
BENIGN_DOMAINS = [
    "wikipedia.org", "github.com", "bbc.co.uk", "amazon.com", "google.com",
    "nytimes.com", "reddit.com", "stackoverflow.com", "youtube.com",
    "nature.com", "who.int", "gov.uk", "nhs.uk", "spotify.com", "microsoft.com",
]


def _random_string(n: int) -> str:
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=n))


def make_synthetic_phishing_url() -> str:
    brand = random.choice(["paypal", "amazon", "apple", "microsoft", "netflix", "hsbc"])
    word = random.choice(SUSPICIOUS_WORDS)
    scheme = random.choice(["http", "https"])
    if random.random() < 0.3:
        # IP-address style host
        host = ".".join(str(random.randint(1, 255)) for _ in range(4))
    else:
        host = f"{brand}-{word}-{_random_string(6)}.{random.choice(['tk', 'xyz', 'top', 'ru', 'info'])}"
    path = f"/{word}/{_random_string(8)}"
    return f"{scheme}://{host}{path}.php?id={random.randint(1000,9999)}"


def make_synthetic_benign_url() -> str:
    domain = random.choice(BENIGN_DOMAINS)
    path_parts = random.choices(
        ["articles", "search", "wiki", "docs", "about", "products", "news", "help"], k=random.randint(0, 2)
    )
    path = "/" + "/".join(path_parts) if path_parts else ""
    query = f"?q={_random_string(5)}" if random.random() < 0.3 else ""
    return f"https://www.{domain}{path}{query}"


def build_synthetic_dataset(n_per_class: int = 3000) -> pd.DataFrame:
    phishing = [make_synthetic_phishing_url() for _ in range(n_per_class)]
    benign = [make_synthetic_benign_url() for _ in range(n_per_class)]
    df = pd.DataFrame(
        {
            "url": phishing + benign,
            "label": [1] * len(phishing) + [0] * len(benign),
            "source": ["synthetic_phishing"] * len(phishing) + ["synthetic_benign"] * len(benign),
        }
    )
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def load_phishtank(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    url_col = next((c for c in df.columns if c.lower() in {"url", "phish_url", "urls"}), None)
    if url_col is None:
        raise ValueError(f"Could not find a URL column in {path}")
    out = pd.DataFrame({"url": df[url_col].astype(str)})
    out["label"] = 1
    out["source"] = "phishtank"
    return out


def load_openphish(path: Path) -> pd.DataFrame:
    urls = [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
    return pd.DataFrame({"url": urls, "label": 1, "source": "openphish"})


def load_tranco(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["rank", "domain"]) if _has_no_header(path) else pd.read_csv(path)
    domain_col = "domain" if "domain" in df.columns else df.columns[-1]
    urls = "https://www." + df[domain_col].astype(str)
    return pd.DataFrame({"url": urls, "label": 0, "source": "tranco"})


def _has_no_header(path: Path) -> bool:
    first_line = path.open().readline()
    return first_line.strip().split(",")[0].isdigit()


def load_uci(path: Path) -> pd.DataFrame:
    """UCI Phishing Websites dataset is feature-encoded, not raw URLs.
    Kept separate for cross-dataset *model* generalisation testing rather
    than being merged into the raw URL corpus."""
    return pd.read_csv(path)


def _fetch_text(url: str, user_agent: str = "phishing-url-detection/1.0") -> str:
    req = Request(url, headers={"User-Agent": user_agent})
    with urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def download_tranco(raw_dir: Path) -> Path:
    import tempfile
    import zipfile
    import urllib.request

    out_path = raw_dir / "tranco_benign.csv"
    logger.info(f"Downloading Tranco top-1M list -> {out_path}")
    with tempfile.TemporaryDirectory() as temp_dir:
        archive_path = Path(temp_dir) / "top-1m.csv.zip"
        urllib.request.urlretrieve(TRANCO_URL, archive_path)
        with zipfile.ZipFile(archive_path) as zf:
            member = next((name for name in zf.namelist() if name.endswith(".csv")), None)
            if member is None:
                raise ValueError("Could not find CSV inside Tranco archive")
            with zf.open(member) as src, open(out_path, "wb") as dst:
                dst.write(src.read())
    return out_path


def scrape_phishtank_pages(max_pages: int = 5) -> pd.DataFrame:
    rows = []
    seen = set()
    for page in range(max_pages):
        url = PHISHTANK_LIST_URL if page == 0 else f"https://phishtank.org/phish_search.php?page={page}&active=y&verified=u"
        logger.info(f"Fetching PhishTank page {page + 1}/{max_pages}: {url}")
        html = _fetch_text(url)
        for match in re.finditer(
            r'<td valign="center" class="value">(https?://[^<]+)<br\s*/?>', html, re.IGNORECASE
        ):
            phish_url = unescape(match.group(1).strip())
            if phish_url not in seen:
                seen.add(phish_url)
                rows.append({"url": phish_url, "label": 1, "source": f"phishtank_page_{page + 1}"})
        if "Older &gt;" not in html and "Older >" not in html:
            break
    if not rows:
        raise RuntimeError("No phishing URLs could be scraped from PhishTank")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Acquire / merge phishing + benign URL data")
    parser.add_argument("--make-sample", action="store_true", help="Generate a synthetic sample dataset")
    parser.add_argument("--download-real", action="store_true", help="Download real Tranco and scrape public PhishTank submissions")
    parser.add_argument("--phishtank-pages", type=int, default=5, help="How many PhishTank pages to scrape when using --download-real")
    parser.add_argument("--max-phishing", type=int, default=5000, help="Optional cap on phishing rows after merging")
    parser.add_argument("--max-benign", type=int, default=5000, help="Optional cap on benign rows after merging")
    parser.add_argument("--n-per-class", type=int, default=3000)
    args = parser.parse_args()

    cfg = load_config()
    set_global_seed(cfg["seed"])
    raw_dir = Path(cfg["paths"]["raw_dir"])

    frames = []

    phishtank_path = raw_dir / cfg["data"]["phishtank_file"]
    openphish_path = raw_dir / cfg["data"]["openphish_file"]
    tranco_path = raw_dir / cfg["data"]["tranco_file"]

    if args.download_real:
        tranco_path = raw_dir / cfg["data"]["tranco_file"]
        if not tranco_path.exists():
            download_tranco(raw_dir)
        phishtank_df = scrape_phishtank_pages(args.phishtank_pages)
        phishtank_df.to_csv(phishtank_path, index=False)
        logger.info(f"Saved scraped PhishTank URLs -> {phishtank_path}")

    if phishtank_path.exists():
        logger.info(f"Loading PhishTank data from {phishtank_path}")
        frames.append(load_phishtank(phishtank_path))
    if openphish_path.exists():
        logger.info(f"Loading OpenPhish data from {openphish_path}")
        frames.append(load_openphish(openphish_path))
    if tranco_path.exists():
        logger.info(f"Loading Tranco benign data from {tranco_path}")
        frames.append(load_tranco(tranco_path))

    if args.make_sample or not frames:
        logger.info(
            "No real data found (or --make-sample requested) -> generating "
            f"synthetic sample dataset ({args.n_per_class} per class)."
        )
        frames.append(build_synthetic_dataset(args.n_per_class))

    merged = pd.concat(frames, ignore_index=True)
    merged["url"] = merged["url"].astype(str).str.strip()
    merged = merged.drop_duplicates(subset="url").reset_index(drop=True)

    if args.max_phishing or args.max_benign:
        phishing = merged[merged["label"] == 1]
        benign = merged[merged["label"] == 0]
        if args.max_phishing and len(phishing) > args.max_phishing:
            phishing = phishing.sample(n=args.max_phishing, random_state=42)
        if args.max_benign and len(benign) > args.max_benign:
            benign = benign.sample(n=args.max_benign, random_state=42)
        merged = pd.concat([phishing, benign], ignore_index=True).sample(frac=1.0, random_state=42)
        merged = merged.reset_index(drop=True)
        logger.info(
            f"Applied real-data caps -> phishing: {len(phishing)}, benign: {len(benign)}, total: {len(merged)}"
        )

    out_path = Path(cfg["paths"]["external_dir"]) / "merged_urls.csv"
    merged.to_csv(out_path, index=False)
    logger.info(f"Saved merged raw dataset: {len(merged)} rows -> {out_path}")
    logger.info(f"Class balance:\n{merged['label'].value_counts()}")
    logger.info(f"Source breakdown:\n{merged['source'].value_counts()}")


if __name__ == "__main__":
    main()

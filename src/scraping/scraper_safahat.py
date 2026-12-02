"""
Collecte des livres de safahat.org (histoire et philosophie).
Écrit data/raw/student_2_books.jsonl, un livre par ligne.
Si le script s'arrête, on relance la même commande et il reprend.
"""
import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# configuration
BASE_URL = "https://www.safahat.org"
STUDENT_ID = "student_2"

# thèmes et URL de leurs pages
THEMES = {
    "histoire": "https://www.safahat.org/books/categories/history/",
    "philosophie": "https://www.safahat.org/books/categories/philosophy/",
}

# page 1 = URL du thème, page n = URL du thème + "n/" (20 livres par page)
PAGE_URL = "{theme_url}{n}/"

# sélecteurs CSS
SELECTORS = {
    "book_links": "li.bookCover > a[href]",            # page du thème
    "title": "article.book div.details > h2",           # page du livre
    "author": "article.book div.details div.author a",  # page du livre
    "description": "article.book div.details div.content p",  # résumé de l'éditeur
    "chapter_links": "div.bookIndex ul.list a[href]",   # sommaire -> pages des chapitres
    # une page de chapitre contient un seul article.chapterContent
    "chapter_text": "article.chapterContent",
    # à enlever du texte (notes de bas de page)
    "chapter_noise": "div.footnote, sup, h2.drafts",
}
REQUIRED_SELECTORS = ("book_links", "title", "chapter_links", "chapter_text")

OUT_DIR = Path("data/raw")
JSONL_PATH = OUT_DIR / "student_2_books.jsonl"

TIMEOUT = (10, 30)            # (connexion, lecture) en secondes
DELAY_RANGE = (1.5, 3.5)      # pause aléatoire entre deux requêtes
MAX_THEME_PAGES = 50          # limite de pages
MAX_TEXT_PAGES = 200
MIN_TEXT_CHARS = 500          # texte trop court = suspect
USER_AGENT = "Mozilla/5.0 (compatible; USTHB-M2-HPC-NLP-student-project)"   # complété par --contact

log = logging.getLogger("safahat")


# réseau
def make_session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "ar,fr;q=0.8,en;q=0.5"})
    retry = Retry(total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    return s


def polite_sleep():
    time.sleep(random.uniform(*DELAY_RANGE))


def fetch_html(session, url):
    # renvoie None si la page n'a pas pu être récupérée
    try:
        r = session.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        r.encoding = r.apparent_encoding if not r.encoding or r.encoding.lower() == "iso-8859-1" else r.encoding
        return BeautifulSoup(r.text, "lxml" if _has_lxml() else "html.parser")
    except requests.exceptions.HTTPError as e:
        log.warning("HTTP %s sur %s", e.response.status_code if e.response is not None else "?", url)
    except requests.exceptions.Timeout:
        log.warning("Timeout sur %s", url)
    except requests.exceptions.RequestException as e:
        log.warning("Erreur réseau sur %s : %s", url, e)
    finally:
        polite_sleep()
    return None


def _has_lxml():
    try:
        import lxml  # noqa: F401
        return True
    except ImportError:
        return False


def robots_allows(url):
    rp = RobotFileParser()
    try:
        rp.set_url(urljoin(BASE_URL, "/robots.txt"))
        rp.read()
        return rp.can_fetch(USER_AGENT, url)
    except Exception:
        log.warning("robots.txt illisible : vérifie manuellement les conditions du site.")
        return True


# extraction
def get_book_links(session, theme_url, max_books):
    links, seen = [], set()
    for n in range(1, MAX_THEME_PAGES + 1):
        url = theme_url if n == 1 else PAGE_URL.format(theme_url=theme_url, n=n)
        soup = fetch_html(session, url)
        if soup is None:
            break
        new = 0
        for a in soup.select(SELECTORS["book_links"]):
            full = urljoin(url, a["href"])
            if full not in seen:
                seen.add(full)
                links.append(full)
                new += 1
                if len(links) >= max_books:
                    return links
        log.info("  page thème %d : +%d (cumul %d)", n, new, len(links))
        if new == 0:      # plus de nouveaux livres : fin de la pagination
            break
    return links


def _text_of(soup, selector):
    if not selector:
        return ""
    el = soup.select_one(selector)
    return el.get_text(" ", strip=True) if el else ""


def parse_book(session, url, theme):
    soup = fetch_html(session, url)
    if soup is None:
        return None
    title = _text_of(soup, SELECTORS["title"])
    author = _text_of(soup, SELECTORS["author"])
    description = "\n".join(p.get_text(" ", strip=True) for p in soup.select(SELECTORS["description"]))
    chapters = []
    for a in soup.select(SELECTORS["chapter_links"]):
        c = urljoin(url, a["href"])
        if c not in chapters:
            chapters.append(c)
    if not title or not chapters:
        log.warning("Titre ou sommaire introuvable pour %s (title=%r, chapitres=%d)", url, title, len(chapters))
        return None

    parts = []
    for c in chapters:
        csoup = fetch_html(session, c)
        if csoup is None:
            log.warning("Chapitre manquant : %s (livre ignoré, sera retenté à la reprise)", c)
            return None   # livre incomplet : on ne le sauvegarde pas
        for el in csoup.select(SELECTORS["chapter_text"]):
            for noise in el.select(SELECTORS["chapter_noise"]):
                noise.decompose()
            parts.append(el.get_text("\n", strip=True))
    text = "\n".join(p for p in parts if p).strip()
    if len(text) < MIN_TEXT_CHARS:
        log.warning("Texte très court (%d car.) pour %s : vérifier 'chapter_text'", len(text), url)
        return None
    return {
        "id": url.rstrip("/").split("/")[-1],      # id Safahat, ex. 28639404
        "title": title,
        "author": author,
        "theme": theme,
        "url": url,
        "text": text,
        "student_id": STUDENT_ID,
        "description": description,
        "n_chapters": len(chapters),
    }


# sauvegarde
def load_done():
    # urls déjà collectées et nombre de livres par thème (pour reprendre)
    done, per_theme = set(), {}
    if JSONL_PATH.exists():
        with JSONL_PATH.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # ligne tronquée par un arrêt brutal
                done.add(rec["url"])
                per_theme[rec["theme"]] = per_theme.get(rec["theme"], 0) + 1
    return done, per_theme


def save_book(rec):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with JSONL_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def check_config():
    problems = []
    if len(THEMES) < 2:
        problems.append("THEMES : renseigne au moins 2 thèmes (nom -> URL).")
    for k in REQUIRED_SELECTORS:
        if not SELECTORS.get(k):
            problems.append(f"SELECTORS['{k}'] non renseigné.")
    if problems:
        sys.exit("Configuration incomplète :\n- " + "\n- ".join(problems) +
                 "\nUtilise --inspect <URL> pour examiner le HTML réel.")


def run(limit):
    check_config()
    session = make_session()
    done, per_theme = load_done()
    for theme, theme_url in THEMES.items():
        if not robots_allows(theme_url):
            log.error("robots.txt interdit %s : thème ignoré.", theme_url)
            continue
        need = limit - per_theme.get(theme, 0)
        if need <= 0:
            log.info("[%s] déjà complet (%d).", theme, limit)
            continue
        log.info("[%s] recherche des liens (%s)", theme, theme_url)
        # on prend plus de liens que nécessaire, au cas où certains échouent
        candidates = [u for u in get_book_links(session, theme_url, limit * 2 + len(done)) if u not in done]
        got = 0
        for url in candidates:
            if got >= need:
                break
            rec = parse_book(session, url, theme)
            if rec:
                save_book(rec)
                done.add(url)
                got += 1
                log.info("[%s] %d/%d  %s", theme, per_theme.get(theme, 0) + got, limit, rec["title"][:60])
        if got < need:
            log.warning("[%s] seulement %d/%d livres récupérés : ajoute des pages/liens ou un autre thème.",
                        theme, per_theme.get(theme, 0) + got, limit)


def inspect(url):
    # affiche la structure d'une page pour retrouver les sélecteurs
    soup = fetch_html(make_session(), url)
    if soup is None:
        sys.exit("Page inaccessible.")
    print("TITLE:", soup.title.string if soup.title else None)
    for h in soup.find_all(["h1", "h2", "h3"])[:15]:
        print(f"<{h.name} class={h.get('class')}> {h.get_text(strip=True)[:80]}")
    print("\n--- 40 premiers liens (classe parente | href | texte) ---")
    for a in soup.find_all("a", href=True)[:40]:
        print(f"{a.parent.name}.{a.parent.get('class')} | {a['href']} | {a.get_text(strip=True)[:50]}")
    print("\n--- 5 éléments contenant le plus de texte ---")
    blocks = sorted(soup.find_all(["div", "article", "section", "p"]),
                    key=lambda e: len(e.get_text(strip=True)), reverse=True)[:5]
    for e in blocks:
        print(f"<{e.name} id={e.get('id')} class={e.get('class')}> {len(e.get_text(strip=True))} car.")
    print("\nCopie ces lignes (ou le HTML via clic droit > Inspecter) pour fixer SELECTORS.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=25, help="livres par thème (3 pour tester, 25 pour la collecte)")
    ap.add_argument("--inspect", metavar="URL", help="affiche la structure d'une page")
    ap.add_argument("--contact", default=os.environ.get("SAFAHAT_CONTACT"),
                    help="e-mail de contact ajouté au User-Agent (bonne pratique de collecte)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    global USER_AGENT
    if args.contact:
        USER_AGENT = USER_AGENT[:-1] + f"; contact: {args.contact})"
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        inspect(args.inspect) if args.inspect else run(args.limit)
    except KeyboardInterrupt:
        log.info("Arrêt manuel : relance la même commande pour reprendre.")


if __name__ == "__main__":
    main()

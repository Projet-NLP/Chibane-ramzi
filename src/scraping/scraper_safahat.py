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
import time
from pathlib import Path
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    import lxml  # noqa: F401
    PARSER = "lxml"
except ImportError:
    PARSER = "html.parser"

BASE_URL = "https://www.safahat.org"
STUDENT_ID = "student_2"

THEMES = {
    "histoire": "https://www.safahat.org/books/categories/history/",
    "philosophie": "https://www.safahat.org/books/categories/philosophy/",
}

# sélecteurs CSS
LIENS_LIVRES = "li.bookCover > a[href]"                # page d'un thème
TITRE = "article.book div.details > h2"                # page d'un livre
AUTEUR = "article.book div.details div.author a"
DESCRIPTION = "article.book div.details div.content p"
LIENS_CHAPITRES = "div.bookIndex ul.list a[href]"      # sommaire du livre
TEXTE = "article.chapterContent"                       # page d'un chapitre
BRUIT = "div.footnote, sup, h2.drafts"                 # notes de bas de page à enlever

JSONL_PATH = Path("data/raw/student_2_books.jsonl")
TIMEOUT = (10, 30)
PAUSE = (1.5, 3.5)           # pause aléatoire entre deux requêtes (secondes)
MAX_PAGES_THEME = 50
MIN_CARACTERES = 500         # texte plus court = livre ignoré
USER_AGENT = "Mozilla/5.0 (compatible; USTHB-M2-HPC-NLP-student-project)"

log = logging.getLogger("safahat")


def make_session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "ar,fr;q=0.8,en;q=0.5"})
    retry = Retry(total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def get_page(session, url):
    # renvoie None si la page n'a pas pu être récupérée
    try:
        r = session.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        if not r.encoding or r.encoding.lower() == "iso-8859-1":
            r.encoding = r.apparent_encoding
        return BeautifulSoup(r.text, PARSER)
    except requests.exceptions.RequestException as e:
        log.warning("Erreur sur %s : %s", url, e)
        return None
    finally:
        time.sleep(random.uniform(*PAUSE))


def robots_allows(url):
    rp = RobotFileParser()
    try:
        rp.set_url(urljoin(BASE_URL, "/robots.txt"))
        rp.read()
        return rp.can_fetch(USER_AGENT, url)
    except Exception:
        log.warning("robots.txt illisible : vérifie manuellement les conditions du site.")
        return True


def get_book_links(session, theme_url, max_books):
    # page 1 = URL du thème, page n = URL du thème + "n/" (20 livres par page)
    links = []
    for n in range(1, MAX_PAGES_THEME + 1):
        url = theme_url if n == 1 else f"{theme_url}{n}/"
        soup = get_page(session, url)
        if soup is None:
            break
        new = 0
        for a in soup.select(LIENS_LIVRES):
            full = urljoin(url, a["href"])
            if full not in links:
                links.append(full)
                new += 1
                if len(links) >= max_books:
                    return links
        log.info("  page %d : +%d (total %d)", n, new, len(links))
        if new == 0:      # plus de nouveaux livres : fin de la pagination
            break
    return links


def texte_de(soup, selector):
    el = soup.select_one(selector)
    return el.get_text(" ", strip=True) if el else ""


def parse_book(session, url, theme):
    soup = get_page(session, url)
    if soup is None:
        return None
    title = texte_de(soup, TITRE)
    author = texte_de(soup, AUTEUR)
    description = "\n".join(p.get_text(" ", strip=True) for p in soup.select(DESCRIPTION))
    chapters = []
    for a in soup.select(LIENS_CHAPITRES):
        c = urljoin(url, a["href"])
        if c not in chapters:
            chapters.append(c)
    if not title or not chapters:
        log.warning("Titre ou sommaire introuvable pour %s", url)
        return None

    parts = []
    for c in chapters:
        csoup = get_page(session, c)
        if csoup is None:
            log.warning("Chapitre manquant : %s (livre ignoré)", c)
            return None   # livre incomplet : on ne le sauvegarde pas
        for el in csoup.select(TEXTE):
            for bruit in el.select(BRUIT):
                bruit.decompose()
            parts.append(el.get_text("\n", strip=True))
    text = "\n".join(p for p in parts if p).strip()
    if len(text) < MIN_CARACTERES:
        log.warning("Texte très court (%d car.) pour %s", len(text), url)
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
    JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JSONL_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run(limit):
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
            log.warning("[%s] seulement %d/%d livres récupérés.", theme, per_theme.get(theme, 0) + got, limit)


def main():
    global USER_AGENT
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=25, help="livres par thème (3 pour tester, 25 pour la collecte)")
    ap.add_argument("--contact", default=os.environ.get("SAFAHAT_CONTACT"),
                    help="e-mail de contact ajouté au User-Agent")
    args = ap.parse_args()
    if args.contact:
        USER_AGENT = USER_AGENT[:-1] + f"; contact: {args.contact})"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(args.limit)
    except KeyboardInterrupt:
        log.info("Arrêt manuel : relance la même commande pour reprendre.")


if __name__ == "__main__":
    main()

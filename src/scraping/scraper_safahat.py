"""
Collecte des livres de safahat.org (histoire et philosophie).
Écrit data/raw/student_2_books.jsonl, un livre par ligne.
Si le script s'arrête, on relance la même commande et il reprend.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

try:
    import lxml  # noqa: F401
    PARSER = "lxml"
except ImportError:
    PARSER = "html.parser"

THEMES = {
    "histoire": "https://www.safahat.org/books/categories/history/",
    "philosophie": "https://www.safahat.org/books/categories/philosophy/",
}

# sélecteurs CSS
LIENS_LIVRES = "li.bookCover > a[href]"            # page d'un thème
TITRE = "article.book div.details > h2"            # page d'un livre
AUTEUR = "article.book div.details div.author a"
DESCRIPTION = "article.book div.details div.content p"
LIENS_CHAPITRES = "div.bookIndex ul.list a[href]"  # sommaire du livre
TEXTE = "article.chapterContent"                   # page d'un chapitre
BRUIT = "div.footnote, sup, h2.drafts"             # notes de bas de page à enlever

FICHIER = Path("data/raw/student_2_books.jsonl")
USER_AGENT = "Mozilla/5.0 (compatible; USTHB-M2-HPC-NLP-student-project)"
MIN_CARACTERES = 500   # texte plus court : livre ignoré


def get_page(url):
    """Télécharge une page (3 essais). Renvoie None si ça échoue."""
    for essai in range(1, 4):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=(10, 30))
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.RequestException(f"HTTP {r.status_code}")
            r.raise_for_status()
            if not r.encoding or r.encoding.lower() == "iso-8859-1":
                r.encoding = r.apparent_encoding
            time.sleep(random.uniform(1.5, 3.5))   # pause entre deux requêtes
            return BeautifulSoup(r.text, PARSER)
        except requests.RequestException as e:
            print(f"Erreur sur {url} (essai {essai}/3) : {e}")
            time.sleep(2 * essai)
    return None


def robots_ok(url):
    rp = RobotFileParser("https://www.safahat.org/robots.txt")
    try:
        rp.read()
        return rp.can_fetch(USER_AGENT, url)
    except Exception:
        return True   # robots.txt illisible : on continue


def get_book_links(theme_url, max_books):
    links = []
    for n in range(1, 51):
        # page 1 = URL du thème, page n = URL du thème + "n/"
        url = theme_url if n == 1 else f"{theme_url}{n}/"
        soup = get_page(url)
        if soup is None:
            break
        nb_avant = len(links)
        for a in soup.select(LIENS_LIVRES):
            lien = urljoin(url, a["href"])
            if lien not in links:
                links.append(lien)
        if len(links) >= max_books:
            return links[:max_books]
        if len(links) == nb_avant:   # plus de nouveaux livres : fin
            break
    return links


def texte(soup, selecteur):
    el = soup.select_one(selecteur)
    return el.get_text(" ", strip=True) if el else ""


def get_book(url, theme):
    """Renvoie le livre sous forme de dictionnaire, ou None s'il est incomplet."""
    soup = get_page(url)
    if soup is None:
        return None
    titre = texte(soup, TITRE)
    chapitres = []
    for a in soup.select(LIENS_CHAPITRES):
        lien = urljoin(url, a["href"])
        if lien not in chapitres:
            chapitres.append(lien)
    if not titre or not chapitres:
        print("Titre ou sommaire introuvable :", url)
        return None

    parties = []
    for lien in chapitres:
        page = get_page(lien)
        if page is None:
            print("Chapitre manquant, livre ignoré :", lien)
            return None
        for article in page.select(TEXTE):
            for bruit in article.select(BRUIT):
                bruit.decompose()
            parties.append(article.get_text("\n", strip=True))
    texte_livre = "\n".join(p for p in parties if p).strip()
    if len(texte_livre) < MIN_CARACTERES:
        print("Texte trop court :", url)
        return None

    return {
        "id": url.rstrip("/").split("/")[-1],      # id Safahat, ex. 28639404
        "title": titre,
        "author": texte(soup, AUTEUR),
        "theme": theme,
        "url": url,
        "text": texte_livre,
        "student_id": "student_2",
        "description": "\n".join(p.get_text(" ", strip=True) for p in soup.select(DESCRIPTION)),
        "n_chapters": len(chapitres),
    }


def livres_deja_faits():
    """Lit le fichier existant : urls déjà collectées et nombre de livres par thème."""
    urls, par_theme = set(), {}
    if FICHIER.exists():
        with FICHIER.open(encoding="utf-8") as f:
            for ligne in f:
                try:
                    livre = json.loads(ligne)
                except json.JSONDecodeError:
                    continue   # dernière ligne coupée par un arrêt brutal
                urls.add(livre["url"])
                par_theme[livre["theme"]] = par_theme.get(livre["theme"], 0) + 1
    return urls, par_theme


def main():
    global USER_AGENT
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=25, help="livres par thème")
    ap.add_argument("--contact", default=os.environ.get("SAFAHAT_CONTACT"),
                    help="e-mail de contact ajouté au User-Agent")
    args = ap.parse_args()
    if args.contact:
        USER_AGENT = USER_AGENT[:-1] + f"; contact: {args.contact})"

    urls, par_theme = livres_deja_faits()
    FICHIER.parent.mkdir(parents=True, exist_ok=True)
    if FICHIER.exists() and not FICHIER.read_bytes().endswith((b"\n", b"")):
        with FICHIER.open("a", encoding="utf-8") as f:
            f.write("\n")   # dernière ligne coupée : on passe à la ligne

    for theme, theme_url in THEMES.items():
        if not robots_ok(theme_url):
            print("robots.txt interdit", theme_url)
            continue
        a_faire = args.limit - par_theme.get(theme, 0)
        if a_faire <= 0:
            print(f"[{theme}] déjà complet")
            continue
        # on prend plus de liens que nécessaire, au cas où certains échouent
        liens = get_book_links(theme_url, args.limit * 2 + len(urls))
        nouveaux = 0
        for url in liens:
            if nouveaux >= a_faire:
                break
            if url in urls:
                continue
            livre = get_book(url, theme)
            if livre:
                with FICHIER.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(livre, ensure_ascii=False) + "\n")
                urls.add(url)
                nouveaux += 1
                print(f"[{theme}] {par_theme.get(theme, 0) + nouveaux}/{args.limit}  {livre['title'][:60]}")
        if nouveaux < a_faire:
            print(f"[{theme}] seulement {par_theme.get(theme, 0) + nouveaux}/{args.limit} livres récupérés")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Arrêt manuel : relance la même commande pour reprendre.")

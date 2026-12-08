"""extract.py: pull a business-description passage out of a 10-K / 20-F / S-1 / F-1 HTML document.

The text is split into 250-word windows. A window that reads like a description of the business
(first-person plural prose about products, customers and markets) scores high. Windows heavy with
digits, legal boilerplate, risk-factor or financial-statement language score low. The three best
non-overlapping windows from the first 70% of the document are kept, in document order.
"""
import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

GOOD = re.compile(r"\b(we|our|customers?|products?|platform|services|solutions|markets?|industry|technology|"
                  r"patients?|clients?|leading|global|provide[sd]?|design|develop|manufactur\w*|operate[sd]?|"
                  r"mission|portfolio|brands?|stores?|network|businesses|segments?)\b", re.I)
BAD = re.compile(r"\b(forward-looking|risk factors?|could|may|might|adversely|liabilit\w*|indemnif\w*|"
                 r"pursuant|registrant|securities act|exchange act|hereby|exhibit|incorporated by reference|"
                 r"shares?|underwrit\w*|dilution|net (?:loss|income)|per share|fiscal|thousands|millions|"
                 r"remuneration|compensation|directors?|officers?|tax(?:es|ation)?|accounting|GAAP|footnote)\b", re.I)
ANCHOR = re.compile(r"\b(Overview|OVERVIEW|Our Company|Our Business|Business Overview|We are an?|We were|"
                    r"We provide|We design|We build|We develop|Our mission|is an? (?:leading|global)|is one of)\b")


def html_text(raw):
    soup = BeautifulSoup(raw, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    for t in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        t.decompose()
    return re.sub(r"\s+", " ", soup.get_text(" ").replace("\xa0", " "))


def score(words):
    s = " ".join(words)
    n = len(words)
    good = len(GOOD.findall(s)) / n
    bad = len(BAD.findall(s)) / n
    digits = len(re.findall(r"\d", s)) / max(len(s), 1)
    sentences = s.count(". ") / n
    return good - 2.0 * bad - 6.0 * digits + 2.0 * min(sentences, 0.06) + (0.03 if ANCHOR.search(" ".join(words[:15])) else 0)


def passage(text, n_windows=3, win=250, step=125):
    words = text.split()
    lim = max(int(len(words) * 0.7), win * 4)
    cands = []
    for st in range(0, max(lim - win, 1), step):
        w = words[st: st + win]
        if len(w) < win // 2:
            break
        cands.append((score(w), st))
    # prefer windows that start at an anchor phrase: move such windows to their anchor
    chosen = []
    for sc, st in sorted(cands, reverse=True):
        if all(abs(st - c) >= win for c in chosen):
            chosen.append(st)
        if len(chosen) == n_windows:
            break
    return " ".join(" ".join(words[st: st + win]) for st in sorted(chosen))


NUM = r"([\d,]+(?:\.\d+)?)"


def _f(x):
    return float(x.rstrip(".").replace(",", ""))


def deal_size(text):
    """Primary offering size from the prospectus cover: shares offered x midpoint of the price range (USD m).
    Returns NaN when either number cannot be found (established stocks, unusual covers)."""
    head = text[:80000]
    shares = price = None
    for pat in [r"offering\s+(?:of\s+)?" + NUM + r"\s+(?:shares|ordinary shares|American Depositary Shares|ADSs)",
                r"(?:We are|we are)\s+offering\s+" + NUM + r"\s+(?:shares|ordinary|American|ADS|Class)",
                r"\b" + NUM + r"\s+Shares\b"]:
        m = re.search(pat, head)
        if m and _f(m.group(1)) >= 100000:
            shares = _f(m.group(1))
            break
    p = re.search(r"between\s+\$\s?" + NUM + r"\s+and\s+\$\s?" + NUM, head)
    if p:
        price = (_f(p.group(1)) + _f(p.group(2))) / 2
    else:
        p = re.search(r"(?:offering price|price per share)[^$]{0,60}\$\s?" + NUM, head)
        if p:
            price = _f(p.group(1))
    return shares * price / 1e6 if shares and price else float("nan")

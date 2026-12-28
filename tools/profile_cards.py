"""Draws assets/contributions.svg and assets/stats.svg from live GitHub data.

Standard library only. Uses GITHUB_TOKEN when it is set (GitHub Actions sets it
up in the workflow) and the public pages otherwise.
"""
import base64
import datetime as dt
import html
import json
import math
import os
import re
import urllib.request

USER = os.environ.get("PROFILE_USER", "Dyplay")
TOKEN = os.environ.get("GITHUB_TOKEN", "")
# Repos whose code is mostly bundled libraries; they would drown out everything else.
EXCLUDE = {"Cloudlino"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")

BG, INK, SOFT = "#000000", "#ffffff", "#a8a8a8"
# top, left wall, right wall for: empty, then low to high
TILES = [
    ("#262626", "#171717", "#111111"),
    ("#6b6b6b", "#484848", "#363636"),
    ("#9c9c9c", "#6c6c6c", "#535353"),
    ("#cdcdcd", "#929292", "#747474"),
    ("#ffffff", "#c4c4c4", "#9a9a9a"),
]


def fetch(url, data=None):
    head = {"User-Agent": "profile-cards"}
    if TOKEN and "api.github.com" in url:
        head["Authorization"] = f"Bearer {TOKEN}"
    body = json.dumps(data).encode() if data else None
    with urllib.request.urlopen(urllib.request.Request(url, body, head), timeout=30) as r:
        return r.read().decode("utf-8")


# ---------------------------------------------------------------- data

def days_from_api():
    q = ("query($u:String!){user(login:$u){contributionsCollection{contributionCalendar{"
         "weeks{contributionDays{date contributionCount}}}}}}")
    res = json.loads(fetch("https://api.github.com/graphql", {"query": q, "variables": {"u": USER}}))
    weeks = res["data"]["user"]["contributionsCollection"]["contributionCalendar"]["weeks"]
    return {d["date"]: d["contributionCount"] for w in weeks for d in w["contributionDays"]}


def days_from_page():
    page = fetch(f"https://github.com/users/{USER}/contributions")
    tips = dict(re.findall(r'<tool-tip[^>]*\bfor="([^"]+)"[^>]*>\s*([^<]*)<', page))
    out = {}
    for td in re.findall(r"<td\b[^>]*\bdata-date=[^>]*>", page):
        date = re.search(r'data-date="([^"]+)"', td).group(1)
        n = re.match(r"([\d,]+) contribution", tips.get(re.search(r'\bid="([^"]+)"', td).group(1), ""))
        out[date] = int(n.group(1).replace(",", "")) if n else 0
    return out


def load_days():
    days = {}
    if TOKEN:
        try:
            days = days_from_api()
        except Exception as e:
            print("GraphQL failed, using the public page:", e)
    days = days or days_from_page()
    if len(days) < 300:
        raise SystemExit(f"only {len(days)} days found, keeping the old cards")
    return sorted((dt.date.fromisoformat(d), n) for d, n in days.items())


def load_stats():
    me = json.loads(fetch(f"https://api.github.com/users/{USER}"))
    repos, page = [], 1
    while True:
        part = json.loads(fetch(f"https://api.github.com/users/{USER}/repos?per_page=100&page={page}"))
        repos += part
        if len(part) < 100:
            break
        page += 1
    langs = {}
    for r in repos:
        if r["fork"] or r["name"] in EXCLUDE or r["name"] == USER:
            continue
        for k, v in json.loads(fetch(r["languages_url"])).items():
            langs[k] = langs.get(k, 0) + v
    return me, langs


# ---------------------------------------------------------------- drawing

def head(w, h, label, css):
    with open(os.path.join(ASSETS, "mono.woff2"), "rb") as f:
        font = base64.b64encode(f.read()).decode()
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
        f'aria-label="{html.escape(label)}"><style>'
        f"@font-face{{font-family:B;src:url(data:font/woff2;base64,{font}) format('woff2')}}"
        f"text{{font:600 13px B,ui-monospace,Menlo,Consolas,monospace;white-space:pre;fill:{SOFT}}}{css}"
        f"@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style>"
        f'<rect width="{w}" height="{h}" rx="14" fill="{BG}"/>'
    )


def contributions(days):
    w, h = 864, 380
    wx, wy, dx, dy = 13.6, 2.9, -9.6, 8.6      # one week / one day on screen
    ox, oy = 92, 104
    start = days[0][0] - dt.timedelta(days=(days[0][0].weekday() + 1) % 7)
    top = max(n for _, n in days) or 1
    total = sum(n for _, n in days)
    groups, months, seen = {}, [], None

    def poly(pts, fill):
        return f'<path d="M{"L".join(f"{x:.1f} {y:.1f}" for x, y in pts)}Z" fill="{fill}"/>'

    for date, n in days:
        week, day = divmod((date - start).days, 7)
        x, y = ox + week * wx + day * dx, oy + week * wy + day * dy
        g = 0.86                                # gap between tiles
        a, b = (wx * g, wy * g), (dx * g, dy * g)
        lvl = 0 if n == 0 else 1 + min(3, int(4 * math.sqrt(n / top) - 1e-9))
        tall = 3 if n == 0 else 10 + 84 * math.sqrt(n / top)
        p0, p1 = (x, y - tall), (x + a[0], y + a[1] - tall)
        p2, p3 = (x + a[0] + b[0], y + a[1] + b[1] - tall), (x + b[0], y + b[1] - tall)
        low = lambda p: (p[0], p[1] + tall)
        t, l, r = TILES[lvl]
        top_face = poly([p0, p1, p2, p3], t)
        if not n:
            top_face = top_face.replace("<path", '<path class="g"')
        shape = poly([p3, p2, low(p2), low(p3)], l) + poly([p1, p2, low(p2), low(p1)], r) + top_face
        tip = f"<title>{date:%b} {date.day}: {n}</title>" if n else ""
        groups.setdefault(week + day, []).append(f"<g>{tip}{shape}</g>" if n else shape)
        if date.day == 1 or seen is None:
            if date.day == 1:
                months.append((week, f"{date:%b}"))
            seen = date.month

    wave = "".join(
        f'<g class="w" style="animation-delay:{k * 0.055 - 6:.2f}s">{"".join(v)}</g>' for k, v in sorted(groups.items())
    )
    labels = "".join(
        f'<text x="{ox + k * wx + 7 * dx - 4:.0f}" y="{oy + k * wy + 7 * dy + 19:.0f}" class="m">{m}</text>'
        for k, m in months
    )
    best = max(days, key=lambda d: d[1])
    run = longest = 0
    for _, n in days:
        run = run + 1 if n else 0
        longest = max(longest, run)
    side = [f"busiest day: {best[1]} on {best[0]:%b} {best[0].day}"] if best[1] else []
    if longest >= 3:
        side.append(f"longest streak: {longest} days")
    css = (
        f".w{{animation:w 6s ease-in-out infinite}}.g{{animation:g 6s ease-in-out infinite;animation-delay:inherit}}"
        f"@keyframes w{{0%,16%,to{{transform:translateY(0)}}8%{{transform:translateY(-9px)}}}}"
        f"@keyframes g{{0%,18%,to{{fill:{TILES[0][0]}}}8%{{fill:#5c5c5c}}}}"
        f".m{{font-size:11px;fill:#808080}}.n{{font-size:46px;fill:{INK}}}"
    )
    svg = head(w, h, f"{total} contributions in the last year", css)
    svg += wave + labels
    svg += f'<text x="{w - 30}" y="62" class="n" text-anchor="end">{total:,}</text>'
    svg += f'<text x="{w - 30}" y="84" text-anchor="end">contributions in the last year</text>'
    svg += "".join(f'<text x="30" y="{h - 26 - 20 * i}">{s}</text>' for i, s in enumerate(reversed(side)))
    return svg + "</svg>"


def stats(me, langs):
    w, rows = 864, sorted(langs.items(), key=lambda kv: -kv[1])[:7]
    whole = sum(langs.values())
    h = 64 + 25 * len(rows) + 18
    cells = 44
    css = (
        f".l{{fill:{INK}}}.b{{fill:#e6e6e6}}.d{{fill:#333333}}.n{{font-size:30px;fill:{INK}}}.p{{fill:{INK}}}"
        ".r{animation:r 9s cubic-bezier(.2,.8,.2,1) infinite both}"
        "@keyframes r{0%{transform:scaleX(0)}14%,94%{transform:scaleX(1)}to{transform:scaleX(0)}}"
    )
    svg = head(w, h, "Languages: " + ", ".join(k for k, _ in rows), css)
    svg += '<text x="30" y="36"><tspan class="p">&gt; </tspan>languages in my public repos</text>'
    cw = 13 * 0.5859375
    for i, (name, size) in enumerate(rows):
        y, share = 66 + i * 25, size / whole
        full = max(1, round(cells * size / rows[0][1]))
        bar = "".join("@" if k % 2 else "#" for k in range(full))
        svg += (
            f'<text x="30" y="{y}" class="l">{html.escape(name)}</text>'
            f'<text x="138" y="{y}" class="d">{"." * cells}</text>'
            f'<clipPath id="c{i}"><rect class="r" style="transform-origin:138px 0;animation-delay:{i * 0.09:.2f}s" '
            f'x="138" y="{y - 14}" width="{full * cw:.1f}" height="20"/></clipPath>'
            f'<g clip-path="url(#c{i})"><rect x="138" y="{y - 14}" width="{full * cw:.1f}" height="20" fill="{BG}"/>'
            f'<text x="138" y="{y}" class="b">{bar}</text></g>'
            f'<text x="{138 + cells * cw + 14:.0f}" y="{y}">{share * 100:.0f}%</text>'
        )
    facts = [(me["public_repos"], "public repos"), (me["followers"], "followers"), (int(me["created_at"][:4]), "on GitHub since")]
    step = (h - 50) / len(facts)
    for i, (n, label) in enumerate(facts):
        y = 58 + i * step
        svg += f'<text x="620" y="{y:.0f}" class="n">{n}</text><text x="620" y="{y + 20:.0f}">{label}</text>'
    return svg + "</svg>"


if __name__ == "__main__":
    days = load_days()
    me, langs = load_stats()
    total = sum(n for _, n in days)
    for name, svg in (("contributions", contributions(days)), ("stats", stats(me, langs))):
        with open(os.path.join(ASSETS, name + ".svg"), "w", encoding="utf-8", newline="\n") as f:
            f.write(svg)
    print(f"{total} contributions, {len(langs)} languages")

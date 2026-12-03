"""Draw panel A of the GraphSAGE figure: how the URL / n-gram graph is built.

Run from the project root:
    uv run python figures/make_graphsage_panel_a.py

Writes figures/graphsage_panel_a.png (300 dpi) and figures/graphsage_panel_a.svg.
Every edge joins a URL to an n-gram it actually contains (the graph is bipartite: no URL-URL
or n-gram-n-gram edges), and each n-gram is a single node shared by all URLs containing it.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

OUT = Path(__file__).parent

# colors matching the rest of the figure
URL_FILL, URL_EDGE = "#bcdaf2", "#3f6f9f"
NGRAM_FILL, NGRAM_EDGE = "#dcc8ea", "#8a5aa8"
EDGE_COLORS = ["#6b8fb5", "#9a7bb8"]  # alternate blue / purple edges, as in the model panel
HIGHLIGHT = "#3f6f9f"
TEXT = "#1f2933"

# n-gram nodes (purple diamonds): position
NGRAMS = {
    "login": (3.3, 5.0),
    ".tk/": (5.1, 3.5),
    "secu": (6.8, 5.1),
}

# URL nodes (blue circles): position, label alignment offset (dx, dy, ha)
URLS = {
    "paypal-secure.tk/login": ((5.8, 6.95), (0.0, 0.68, "center")),
    "apple-id-verify.xyz/login": ((1.25, 6.55), (0.0, 0.68, "center")),
    "bonus-login.xyz": ((1.0, 3.9), (0.0, -0.72, "center")),
    "login-verify.top": ((2.5, 1.95), (0.0, -0.72, "center")),
    "free-gift.tk/claim": ((4.7, 1.25), (0.0, -0.72, "center")),
    "secure-update.tk/account": ((7.6, 2.4), (0.0, -0.72, "center")),
    "account-secure.top": ((8.7, 5.9), (0.0, 0.68, "center")),
}

# edges: URL -> n-grams it contains (checked below)
EDGES = {
    "paypal-secure.tk/login": ["login", ".tk/", "secu"],
    "apple-id-verify.xyz/login": ["login"],
    "bonus-login.xyz": ["login"],
    "login-verify.top": ["login"],
    "free-gift.tk/claim": [".tk/"],
    "secure-update.tk/account": [".tk/", "secu"],
    "account-secure.top": ["secu"],
}
# two-hop path to highlight: URL -> n-gram -> URL
HIGHLIGHT_PATH = [("paypal-secure.tk/login", "login"), ("apple-id-verify.xyz/login", "login")]

for url, grams in EDGES.items():
    for g in grams:
        assert g in url, f"{url!r} does not contain {g!r}"

fig, ax = plt.subplots(figsize=(7.2, 8.2))
ax.set_xlim(-0.3, 10.0)
ax.set_ylim(-3.4, 9.6)
ax.set_aspect("equal")
ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"

ax.text(-0.2, 9.25, "A.", fontsize=19, fontweight="bold", color=TEXT, va="center")
ax.text(0.65, 9.25, "Graph construction", fontsize=19, color=TEXT, va="center")

# edges
k = 0
for url, grams in EDGES.items():
    (ux, uy), _ = URLS[url]
    for g in grams:
        gx, gy = NGRAMS[g]
        hot = (url, g) in HIGHLIGHT_PATH
        ax.plot([ux, gx], [uy, gy], color=HIGHLIGHT if hot else EDGE_COLORS[k % 2],
                lw=4.2 if hot else 1.4, alpha=1.0 if hot else 0.85, zorder=1, solid_capstyle="round")
        k += 1

# URL nodes
for url, ((x, y), (dx, dy, ha)) in URLS.items():
    ax.scatter(x, y, s=1150, c=URL_FILL, edgecolors=URL_EDGE, linewidths=1.6, zorder=3)
    ax.text(x + dx, y + dy, url, fontsize=10.5, ha=ha, va="center", color=TEXT, zorder=4)

# n-gram nodes
for g, (x, y) in NGRAMS.items():
    ax.scatter(x, y, s=2600, marker="D", c=NGRAM_FILL, edgecolors=NGRAM_EDGE, linewidths=1.6, zorder=3)
    ax.text(x, y, g, fontsize=12, ha="center", va="center", color=TEXT, zorder=4)

# annotation for the 2-hop path
ax.text(3.35, 8.35, "URLs sharing an n-gram\nare 2 hops apart", fontsize=11, ha="center", va="center", color=TEXT)
ax.add_patch(FancyArrowPatch((3.35, 7.85), (3.3, 5.6), arrowstyle="-|>", mutation_scale=14,
                             connectionstyle="arc3,rad=0.15", color=TEXT, lw=1.2, zorder=5))

# legend
ly = -0.55
ax.scatter(0.55, ly, s=420, c=URL_FILL, edgecolors=URL_EDGE, linewidths=1.4)
ax.text(1.0, ly, "URL node", fontsize=11.5, va="center", color=TEXT)
ax.scatter(3.75, ly, s=650, marker="D", c=NGRAM_FILL, edgecolors=NGRAM_EDGE, linewidths=1.4)
ax.text(4.45, ly, "n-gram node", fontsize=11.5, va="center", color=TEXT)
ax.plot([6.95, 7.65], [ly, ly], color=HIGHLIGHT, lw=4.2, solid_capstyle="round")
ax.text(7.85, ly, "2-hop path", fontsize=11.5, va="center", color=TEXT)

# captions
captions = [
    (r"$\bf{Full\ graph}$: 510,107 URL nodes · 199,924 n-gram nodes", "(TF-IDF character 3–5-grams)"),
    (r"$\bf{Edges}$: each URL → its top-20 n-grams by TF-IDF", "weight (~10.1M edges); edge weights normalized"),
    ("N-grams found in more than 5% of training URLs", '(e.g. "com") are removed'),
]
y = -1.35
for first, second in captions:
    ax.text(-0.2, y, first, fontsize=11, va="center", color=TEXT)
    ax.text(-0.2, y - 0.42, second, fontsize=11, va="center", color=TEXT)
    y -= 0.98

fig.savefig(OUT / "graphsage_panel_a.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(OUT / "graphsage_panel_a.svg", bbox_inches="tight", facecolor="white")
print("saved", OUT / "graphsage_panel_a.png", "and .svg")

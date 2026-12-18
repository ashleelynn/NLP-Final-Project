"""Shared pieces: prompt text, the page-context variants (experiment E2) and site names."""
import os
import re

SYSTEM = (
    "You predict how a web page changes after an action. The page is given as an "
    "accessibility tree, one item per line. Answer with three lists: New items, "
    "Deleted items and Updated items. Write each item on its own line exactly as "
    "it would appear in the tree. Write None for an empty list."
)
SYSTEM_RATIONALE = SYSTEM + " First reason briefly about what the action does, then write </think> and the three lists."

_ACT_ID = re.compile(r"^\w+ \[(\d+)\]")
_PORT = re.compile(r":(\d{4})")
SITES = {"7770": "shopping", "7780": "shopping_admin", "8023": "gitlab", "9999": "reddit", "3000": "map"}


def model_path(name):
    """Where to load a model from: a local copy if one was fetched from Cloud Storage, else the Hub name."""
    base = os.environ.get("WEBWM_HF")
    local = os.path.join(base, name.split("/")[-1]) if base else None
    return local if local and os.path.isdir(local) else name


def site_of(url):
    m = _PORT.search(str(url))
    return SITES.get(m.group(1) if m else "", "other")


def acted_line(page_lines, action):
    """Index of the line holding the element the action names, or None."""
    m = _ACT_ID.match(action)
    if not m:
        return None
    key = "[" + m.group(1) + "]"
    return next((i for i, l in enumerate(page_lines) if key in l), None)


def window(page_lines, center, k):
    """Lines within k of center. With no center, the first 2k+1 lines."""
    if center is None:
        return page_lines[: 2 * k + 1]
    return page_lines[max(0, center - k): center + k + 1]


def make_page(page, action, context):
    """context: 'full', 'none', or 'window<k>' such as 'window5'."""
    if context == "none":
        return ""
    lines = page.split("\n")
    if context == "full":
        return page
    k = int(context.replace("window", ""))
    return "\n".join(window(lines, acted_line(lines, action), k))


def user_text(row, page_text):
    parts = ["OBJECTIVE: " + row["objective"], "URL: " + row["url"]]
    if page_text:
        parts.append("PAGE:\n" + page_text)
    parts.append("ACTION: " + row["action"])
    return "\n".join(parts)

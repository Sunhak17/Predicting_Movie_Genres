import json
import threading
import urllib.parse
import urllib.request

from app.core.config import POSTER_CACHE_PATH

try:
    _cache: dict[str, str | None] = json.loads(POSTER_CACHE_PATH.read_text(encoding="utf-8"))
except (OSError, ValueError):
    _cache = {}
_lock = threading.Lock()

def fetch_poster(wiki_url: str) -> str | None:
    if wiki_url in _cache:
        return _cache[wiki_url]
    slug = urllib.parse.unquote(wiki_url.rsplit("/wiki/", 1)[-1]).split("#", 1)[0]
    if not slug:
        return None
    api = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(slug, safe="")
    req = urllib.request.Request(api, headers={"User-Agent": "MoviePlotAnalyzer-demo/1.0 (student project)"})
    try:
        with urllib.request.urlopen(req, timeout=6) as res:
            data = json.load(res)
        image = (data.get("thumbnail") or data.get("originalimage") or {}).get("source")
    except Exception:
        return None  # network problem: don't cache, try again next time
    with _lock:
        _cache[wiki_url] = image
        POSTER_CACHE_PATH.write_text(json.dumps(_cache), encoding="utf-8")
    return image

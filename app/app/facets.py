import base64
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin

import requests
from app.config import FILTERS_URL, REQUEST_TIMEOUT


def get_filters() -> Dict[str, Any]:
    r = requests.get(FILTERS_URL, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return r.json()


def _is_numeric_id_list(v: Any) -> bool:
    if not isinstance(v, list) or not v:
        return False
    return all(isinstance(x, (int, float)) for x in v)


def extract_facet_groups(filters_json: Dict[str, Any]) -> List[str]:
    groups: List[str] = []
    for k, v in filters_json.items():
        if k in ("_hash", "_sorts"):
            continue
        if isinstance(v, dict):
            if any(_is_numeric_id_list(lst) for lst in v.values()):
                groups.append(k)
    return groups


def discover_slab_ids(filters_json: Dict[str, Any]) -> List[int]:
    ids = set()

    def scan(obj: Any):
        if isinstance(obj, dict):
            for kk, vv in obj.items():
                if kk in ("_hash", "_sorts"):
                    continue
                scan(vv)
        elif _is_numeric_id_list(obj):
            for x in obj:
                try:
                    ids.add(int(x))
                except Exception:
                    pass

    scan(filters_json)
    return sorted(ids)


def extract_facets_from_slab(slab_id: int, filters_json: Dict[str, Any]) -> Dict[str, List[str]]:
    sid = int(slab_id)
    facets: Dict[str, List[str]] = {}
    for group, mapping in filters_json.items():
        if group in ("_hash", "_sorts"):
            continue
        if not isinstance(mapping, dict):
            continue
        values: List[str] = []
        for label, arr in mapping.items():
            if _is_numeric_id_list(arr) and sid in {int(x) for x in arr}:
                values.append(str(label))
        if values:
            facets[group] = sorted(set(values))
    return facets


_BASE64_RE = re.compile(r"^[A-Za-z0-9+/=_\s-]+$")  # includes URL-safe '-' and '_'

def _extract_base64_payload(s: str) -> Optional[str]:
    """
    Accepts either a raw Base64 string or a data URL like:
      data:image/jpeg;base64,/9j/...
    Returns the cleaned Base64 payload (no whitespace, standard alphabet), or None.
    """
    s = s.strip()
    if not s:
        return None

    # data: URL -> keep only the part after the first comma
    if s.lower().startswith("data:image/"):
        comma = s.find(",")
        if comma == -1:
            return None
        s = s[comma + 1 :]

    # Remove whitespace
    s = re.sub(r"\s+", "", s)

    # Must look like Base64
    if not _BASE64_RE.match(s):
        return None

    # Normalize URL-safe Base64 to standard alphabet
    s = s.replace("-", "+").replace("_", "/")

    # Pad to multiple of 4
    rem = len(s) % 4
    if rem:
        s += "=" * (4 - rem)

    return s or None


def _looks_like_image(b: bytes) -> bool:
    """Basic magic-number checks for common image formats."""
    return (
        b.startswith(b"\xFF\xD8\xFF")  # JPEG
        or b.startswith(b"\x89PNG\r\n\x1a\n")  # PNG
        or b.startswith(b"GIF87a") or b.startswith(b"GIF89a")  # GIF
        or (len(b) >= 12 and b.startswith(b"RIFF") and b[8:12] == b"WEBP")  # WebP
    )


def extract_image_bytes(slab_json: Dict[str, Any]) -> Optional[bytes]:
    """
    Decode and return the image BYTES from slab_json['image'] only.
    - If 'image' is a Base64 payload or data:image/*;base64 URL, returns decoded bytes.
    - Ignores all other fields (e.g., 'imageUrl').
    - Returns None if missing/invalid/not an image.
    """
    v = slab_json.get("image")
    if not isinstance(v, str):
        return None

    b64 = _extract_base64_payload(v)
    if not b64:
        return None

    # Try strict Base64 decode; fall back to urlsafe if needed
    try:
        data = base64.b64decode(b64, validate=True)
    except Exception:
        try:
            data = base64.urlsafe_b64decode(b64)
        except Exception:
            return None

    # Ensure it looks like an image
    if not _looks_like_image(data):
        return None

    return data


DAZ_BASE = "https://www.daz3d.com"

def extract_daz_image_url(slab_json: Dict[str, Any], *, unwrap_to_gcdn: bool = True) -> Optional[str]:
    v = slab_json.get("imageUrl")
    if not isinstance(v, str) or not v.strip():
        return None

    # Make absolute if it's a site-relative path
    url = urljoin(DAZ_BASE, v)

    if unwrap_to_gcdn:
        # If this is a Cloudflare-resized path, pull out the original gcdn URL
        m = re.search(r"https://gcdn\.daz3d\.com/\S+", url)
        if m:
            url = m.group(0)

    return url


def _flatten_strings(obj: Any, limit_each: int, out: List[str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _flatten_strings(v, limit_each, out)
    elif isinstance(obj, list):
        for it in obj:
            _flatten_strings(it, limit_each, out)
    elif isinstance(obj, str):
        s = obj.strip()
        if s and not s.lower().startswith("http"):
            out.append(s[:limit_each])


def extract_search_text(
        slab_json: Dict[str, Any],
        facets: Dict[str, List[str]],
        max_length: int = 6000
) -> str:
    parts: List[str] = []

    name = slab_json.get("name")
    if isinstance(name, str):
        parts.append(name.strip())

    stype = slab_json.get("type")
    if isinstance(stype, str):
        parts.append(stype.strip())

    prices = slab_json.get("prices")
    if isinstance(prices, dict):
        for k in ("DAZ", "USD"):
            v = prices.get(k)
            if isinstance(v, str):
                parts.append(v.strip())

    licenses = slab_json.get("licenses")
    if isinstance(licenses, list):
        for l in licenses:
            if isinstance(l, str):
                parts.append(l.strip())

    for grp, vals in facets.items():
        for v in vals:
            parts.append(str(v))

    _flatten_strings(slab_json.get("categoriesData"), 400, parts)
    _flatten_strings(slab_json.get("figureData"), 400, parts)

    s = " ".join(parts).strip()
    if len(s) > max_length:
        s = s[:max_length]
    return s


def discover_child_slabs(slab_json: Dict[str, Any]) -> List[int]:
    raw = slab_json.get("subProductIDs", [])
    out: List[int] = []
    if isinstance(raw, list):
        for x in raw:
            if isinstance(x, (int, float)):
                out.append(int(x))
    return sorted(set(out))

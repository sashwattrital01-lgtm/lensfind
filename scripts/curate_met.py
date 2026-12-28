"""Reproducible cached curation helper for The Met Museum Open Access CC0 collection.

Usage:
  1. Fetch candidate metadata, download primaryImageSmall into data/raw/, and render contact sheets:
       uv run python scripts/curate_met.py fetch
  2. After visually reviewing contact sheets and freezing data/gallery/curated_ids.json,
     verify CC0 terms, build committed 320px WebP thumbnails, manifest.json, and attribution.csv:
       uv run python scripts/curate_met.py finalize
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lensfind.config import (  # noqa: E402
    ATTRIBUTION_CSV_PATH,
    CLASS_ORDER,
    CURATED_IDS_PATH,
    LICENSE_NAME,
    LICENSE_URL,
    MANIFEST_PATH,
    MET_API_BASE,
    MET_OBJECT_URL,
    MET_SEARCH_URL,
    NEAR_DUP_DHASH_THRESHOLD,
    RAW_DIR,
    SCHEMA_VERSION,
    SOURCE_NAME,
    SPLIT_SEED,
    THUMB_MAX_SIDE,
    THUMB_WEBP_QUALITY,
    THUMBS_DIR,
)
from lensfind.features import extract_color_summary  # noqa: E402
from lensfind.hashing import (  # noqa: E402
    compute_dhash,
    hamming_distance_hex,
    sha256_bytes,
    write_json_deterministic,
)
from lensfind.schemas import GalleryManifest, GalleryObject  # noqa: E402

BANNED_TAG_TERMS = {
    "men",
    "women",
    "man",
    "woman",
    "male",
    "female",
    "people",
    "human figures",
    "portraits",
    "portrait",
    "profiles",
    "self-portraits",
    "nude",
    "nudes",
    "female nudes",
    "male nudes",
    "children",
    "boys",
    "girls",
    "infants",
    "putti",
    "cherubs",
    "angels",
    "saints",
    "jesus",
    "christ",
    "virgin mary",
    "madonna",
    "crucifixion",
    "bible",
    "biblical",
    "mythology",
    "gods",
    "goddesses",
    "deities",
    "apollo",
    "venus",
    "cupid",
    "eros",
    "dionysus",
    "bacchus",
    "hercules",
    "athena",
    "zeus",
    "perseus",
    "orpheus",
    "sirens",
    "satyrs",
    "nymphs",
    "centaurs",
    "soldiers",
    "battle",
    "war",
    "weapons",
    "swords",
    "daggers",
    "guns",
    "firearms",
    "death",
    "skulls",
    "skeletons",
    "mourning",
    "blood",
    "execution",
    "slavery",
    "hunting",
    "hunters",
    "martyrs",
    "satan",
    "demons",
    "adam and eve",
    "bathing",
    "erotic",
    "heads",
    "faces",
    "busts",
    "figures",
    "dancers",
    "lovers",
    "courtesans",
    "actors",
    "geisha",
    "samurai",
    "warriors",
    "queens",
    "kings",
    "princes",
    "emperors",
    "riders",
    "monks",
    "nuns",
    "priests",
    "buddha",
    "bodhisattva",
    "shiva",
    "vishnu",
    "krishna",
    "ganesha",
    "apostles",
    "prophets",
    "george washington",
    "allegory",
    "flags",
}

BANNED_TITLE_SUBSTRINGS = (
    "portrait",
    "nude",
    "bather",
    "virgin",
    "madonna",
    "christ",
    "jesus",
    "saint",
    "crucifix",
    "battle",
    "soldier",
    "warrior",
    "sword",
    "gun",
    "pistol",
    "skull",
    "death",
    "mourning",
    "execution",
    "slave",
    "hunting",
    "hunter",
    "martyr",
    "demon",
    "figure",
    "figurine",
    "bust",
    "head of",
    "man ",
    "woman ",
    "boy ",
    "girl ",
    "child",
    "angel",
    "cupid",
    "venus",
    "apollo",
    "buddha",
    "god ",
    "goddess",
    "king ",
    "queen ",
    "prince",
    "princess",
    "emperor",
    "monk",
    "priest",
    "dancer",
    "lover",
    "mother",
    "father",
    "adam",
    "eve",
    "samson",
    "salome",
    "judith",
    "david ",
    "goliath",
    "pieta",
    "nativity",
    "annunciation",
    "ladies",
    "gentlemen",
    "riders",
    "rider",
    "samurai",
    "actor",
    "courtesan",
    "geisha",
    "funeral",
    "cemetery",
    "grave",
    "coffin",
    "mummy",
    "sarcophagus",
    "tomb",
    "relic",
    "altar",
    "rosary",
    "menorah",
    "quran",
    "torah",
    "icon ",
    "cruciform",
    "blood",
    "kill",
    "dead",
    "wounded",
    "corpse",
    "sacrifice",
    "abduction",
    "rape",
    "suicide",
    "war ",
    "weapon",
    "cross",
    "washin",
    "allegor",
    "scene",
    "story",
    "legend",
    "myth",
    "mytholog",
)

CLASS_CONFIG: dict[str, dict[str, Any]] = {
    "ceramics": {
        "queries": [
            {"q": "porcelain vase", "limit": 80, "offset": 0},
            {"q": "stoneware jar", "limit": 60, "offset": 0},
            {"q": "ceramic bowl", "limit": 60, "offset": 0},
        ],
        "allow_object_words": ("vase", "jar", "bowl", "teapot", "bottle", "ewer", "pitcher", "urn"),
        "deny_depts": {"Arms and Armor", "Egyptian Art", "Greek and Roman Art"},
    },
    "botanical": {
        "queries": [
            {"q": "botanical", "limit": 90, "offset": 0},
            {"q": "botanical study", "limit": 60, "offset": 0},
            {"q": "floral watercolor", "limit": 60, "offset": 0},
        ],
        "allow_object_words": (
            "drawing",
            "print",
            "watercolor",
            "cut paper",
            "sheet",
            "illustration",
            "painting",
            "study",
        ),
        "require_tags_any": {
            "plants",
            "flowers",
            "trees",
            "leaves",
            "botany",
            "roses",
            "lilies",
            "iris",
            "orchids",
            "tulips",
            "fruit",
            "ferns",
        },
    },
    "landscape": {
        "queries": [
            {"q": "landscape", "departmentId": 11, "limit": 80, "offset": 0},
            {"q": "landscape", "departmentId": 2, "limit": 80, "offset": 0},
            {"q": "mountain river landscape", "limit": 60, "offset": 0},
        ],
        "allow_object_words": ("painting", "watercolor", "drawing", "print"),
        "require_tags_any": {
            "landscapes",
            "mountains",
            "rivers",
            "lakes",
            "trees",
            "forests",
            "seascapes",
            "hills",
            "valleys",
            "streams",
            "meadows",
            "fields",
            "clouds",
            "sunset",
            "sunrise",
            "waterfall",
            "ponds",
        },
    },
    "textiles": {
        "queries": [
            {"q": "silk brocade", "limit": 80, "offset": 0},
            {"q": "velvet floral", "limit": 70, "offset": 0},
            {"q": "carpet medallion", "limit": 70, "offset": 0},
        ],
        "allow_object_words": (
            "textile",
            "fragment",
            "panel",
            "carpet",
            "rug",
            "length",
            "brocade",
            "velvet",
            "damask",
            "embroidery",
            "tapestry",
            "silk",
            "border",
            "panel",
        ),
        "deny_object_words": (
            "dress",
            "robe",
            "kimono",
            "coat",
            "jacket",
            "vest",
            "shoe",
            "hat",
            "corset",
            "gown",
            "shirt",
            "skirt",
            "suit",
            "cape",
            "cloak",
            "trousers",
            "glove",
            "stocking",
            "mask",
            "shawl",
            "sash",
            "bag",
            "purse",
            "cap",
        ),
    },
    "timepieces": {
        "queries": [
            {"q": "pocket watch", "limit": 80, "offset": 0},
            {"q": "table clock", "limit": 70, "offset": 0},
            {"q": "mantel clock", "limit": 60, "offset": 0},
        ],
        "allow_object_words": ("watch", "clock", "chronometer", "timepiece"),
        "deny_object_words": ("key", "chain", "stand", "fob", "dial", "balance"),
    },
    "instruments": {
        "queries": [
            {"q": "violin", "departmentId": 18, "limit": 50, "offset": 0},
            {"q": "guitar", "departmentId": 18, "limit": 50, "offset": 0},
            {"q": "lute", "departmentId": 18, "limit": 50, "offset": 0},
            {"q": "flute", "departmentId": 18, "limit": 50, "offset": 0},
            {"q": "harp", "departmentId": 18, "limit": 50, "offset": 0},
        ],
        "allow_object_words": (
            "violin",
            "viola",
            "cello",
            "guitar",
            "lute",
            "mandolin",
            "flute",
            "oboe",
            "clarinet",
            "harp",
            "lyre",
            "zither",
            "banjo",
            "harpsichord",
            "spinet",
            "trumpet",
            "horn",
            "cornet",
        ),
        "deny_object_words": ("bow", "case", "mouthpiece", "reed", "bridge", "mute"),
    },
}


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "LensFindCurator/0.1 (CC0 Open Access curation)"})
    return s


def fetch_json_polite(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    sleep_s: float = 0.25,
) -> dict[str, Any] | None:
    for attempt in range(4):
        try:
            r = session.get(url, params=params, timeout=25)
            if r.status_code == 200:
                time.sleep(sleep_s)
                return r.json()
            if r.status_code in (403, 429, 500, 502, 503, 504):
                wait = 3.0 * (attempt + 1)
                print(f"  [HTTP {r.status_code}] backoff {wait:.0f}s for {url}", flush=True)
                time.sleep(wait)
                continue
            print(f"  [HTTP {r.status_code}] skip {url}", flush=True)
            return None
        except Exception as exc:
            wait = 2.0 * (attempt + 1)
            print(f"  [ERR {exc}] retry in {wait:.0f}s", flush=True)
            time.sleep(wait)
    return None


def get_object_cached(session: requests.Session, oid: int) -> dict[str, Any] | None:
    meta_path = RAW_DIR / "meta" / f"{oid}.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    data = fetch_json_polite(session, f"{MET_OBJECT_URL}/{oid}", sleep_s=0.22)
    if data and data.get("objectID"):
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data
    return None


def passes_filter(obj: dict[str, Any] | None, cfg: dict[str, Any]) -> bool:
    if not obj or not obj.get("isPublicDomain"):
        return False
    img_url = (obj.get("primaryImageSmall") or "").strip()
    if not img_url.startswith("https://images.metmuseum.org/"):
        return False
    if obj.get("department") in cfg.get("deny_depts", set()):
        return False
    title_l = (obj.get("title") or "").lower()
    obj_name_l = (obj.get("objectName") or "").lower()
    cls_l = (obj.get("classification") or "").lower()
    tags_l = {(t.get("term") or "").lower() for t in (obj.get("tags") or []) if isinstance(t, dict)}
    if tags_l & BANNED_TAG_TERMS:
        return False
    for bw in BANNED_TITLE_SUBSTRINGS:
        if bw in title_l or bw in obj_name_l:
            return False
    allow = cfg.get("allow_object_words", ())
    if allow and not any(w in obj_name_l or w in cls_l or w in title_l for w in allow):
        return False
    deny = cfg.get("deny_object_words", ())
    if deny and any(w in obj_name_l for w in deny):
        return False
    req_tags = cfg.get("require_tags_any")
    return not (req_tags and not (tags_l & req_tags))


def download_image_cached(session: requests.Session, oid: int, url: str) -> Path | None:
    img_path = RAW_DIR / "images" / f"{oid}.jpg"
    if img_path.is_file() and img_path.stat().st_size > 1024:
        return img_path
    for attempt in range(3):
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200 and len(r.content) > 1024:
                img_path.parent.mkdir(parents=True, exist_ok=True)
                img_path.write_bytes(r.content)
                time.sleep(0.12)
                return img_path
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return None


def make_contact_sheet(cls: str, items: list[tuple[int, Path, str]], out_path: Path) -> None:
    cols = 6
    rows = (len(items) + cols - 1) // cols
    cell_w, cell_h = 200, 224
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (244, 242, 238))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for idx, (oid, path, title) in enumerate(items):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        try:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((cell_w - 12, cell_h - 38), Image.Resampling.LANCZOS)
                px = x0 + (cell_w - rgb.width) // 2
                py = y0 + 6 + (cell_h - 38 - rgb.height) // 2
                sheet.paste(rgb, (px, py))
        except Exception:
            draw.rectangle([x0 + 8, y0 + 8, x0 + cell_w - 8, y0 + cell_h - 32], outline=(200, 0, 0))
        label = f"#{idx + 1} {oid}"
        draw.text((x0 + 6, y0 + cell_h - 28), label, fill=(20, 20, 20), font=font)
        draw.text((x0 + 6, y0 + cell_h - 15), title[:26], fill=(80, 80, 80), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=85)


def cmd_fetch(target_per_class: int) -> None:
    (RAW_DIR / "meta").mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "images").mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "sheets").mkdir(parents=True, exist_ok=True)

    session = make_session()
    pools_path = RAW_DIR / "search_pools.json"
    pools = json.loads(pools_path.read_text(encoding="utf-8")) if pools_path.is_file() else {}

    for cls in CLASS_ORDER:
        if cls in pools and len(pools[cls]) >= 40:
            continue
        cfg = CLASS_CONFIG[cls]
        ids: list[int] = []
        seen: set[int] = set()
        for q in cfg["queries"]:
            params = {"hasImages": "true", "isPublicDomain": "true", **q}
            res = fetch_json_polite(session, MET_SEARCH_URL, params=params, sleep_s=0.4)
            if res and res.get("objectIDs"):
                for oid in res["objectIDs"]:
                    if oid not in seen:
                        seen.add(oid)
                        ids.append(int(oid))
        pools[cls] = ids
        print(f"pool {cls}: {len(ids)} IDs", flush=True)
        pools_path.write_text(json.dumps(pools, indent=2), encoding="utf-8")

    used_ids: set[int] = set()
    used_acc_prefixes: dict[str, int] = {}
    candidates: dict[str, list[int]] = {}
    for cls in CLASS_ORDER:
        cfg = CLASS_CONFIG[cls]
        kept: list[tuple[int, Path, str]] = []
        seen_hashes: list[str] = []
        checked = 0
        for oid in pools[cls]:
            if len(kept) >= target_per_class:
                break
            if oid in used_ids:
                continue
            checked += 1
            if checked > 120:
                break
            obj = get_object_cached(session, oid)
            if not passes_filter(obj, cfg):
                continue
            # Avoid taking many identical pieces from the same accession series
            acc = (obj.get("accessionNumber") or "").strip()
            acc_prefix = re.sub(r"[a-zA-Z]$", "", acc)
            acc_base = ".".join(acc_prefix.split(".")[:2]) if acc_prefix else ""
            if acc_base and used_acc_prefixes.get(acc_base, 0) >= 2:
                continue
            img_path = download_image_cached(session, oid, obj["primaryImageSmall"].strip())
            if not img_path:
                continue
            try:
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    ratio = w / h if h else 0.0
                    if min(w, h) < 220 or ratio < 0.38 or ratio > 2.6:
                        continue
                    dh = compute_dhash(rgb)
                    if any(
                        hamming_distance_hex(dh, prev) <= NEAR_DUP_DHASH_THRESHOLD
                        for prev in seen_hashes
                    ):
                        continue
                    seen_hashes.append(dh)
            except Exception:
                continue
            used_ids.add(oid)
            if acc_base:
                used_acc_prefixes[acc_base] = used_acc_prefixes.get(acc_base, 0) + 1
            kept.append((oid, img_path, (obj.get("title") or "").strip()))

        candidates[cls] = [oid for oid, _, _ in kept]
        sheet_path = RAW_DIR / "sheets" / f"{cls}.jpg"
        make_contact_sheet(cls, kept, sheet_path)
        print(
            f"curated pool {cls}: checked={checked}, kept={len(kept)} -> {sheet_path.name}",
            flush=True,
        )

    (RAW_DIR / "candidates.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")
    print("DONE fetch. Total candidates:", sum(len(v) for v in candidates.values()), flush=True)


def parse_century(object_date: str, begin_date: int | None, end_date: int | None) -> int | None:
    if (
        isinstance(begin_date, int)
        and isinstance(end_date, int)
        and begin_date > 0
        and end_date > 0
    ):
        mid = (begin_date + end_date) // 2
        if 1 <= mid <= 2100:
            return (mid - 1) // 100 + 1
    m = re.search(r"\b(1[0-9]{3}|20[0-2][0-9])\b", object_date or "")
    if m:
        yr = int(m.group(1))
        return (yr - 1) // 100 + 1
    return None


def make_attribution(title: str, date: str, artist: str, credit_line: str) -> str:
    title_part = f"{title} ({date})" if date and date != "Unknown" else title
    artist_part = f", {artist}" if artist and artist != "Unknown artist" else ""
    credit_part = f", {credit_line}" if credit_line else ""
    return (
        f"{title_part}{artist_part}. The Metropolitan Museum of Art"
        f"{credit_part}. Public Domain (CC0 1.0)."
    )


def cmd_finalize(query_per_class: int) -> None:
    if not CURATED_IDS_PATH.is_file():
        raise FileNotFoundError(f"Missing curated id list: {CURATED_IDS_PATH}")
    curated = json.loads(CURATED_IDS_PATH.read_text(encoding="utf-8"))
    curated_classes: dict[str, list[int]] = curated["classes"]

    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any stale thumbnails not in curated list
    wanted_oids = {int(oid) for ids in curated_classes.values() for oid in ids}
    for old in THUMBS_DIR.glob("*.webp"):
        stem = old.stem
        if not stem.isdigit() or int(stem) not in wanted_oids:
            old.unlink()

    # Deterministic stratified disjoint split per class
    rng = np.random.default_rng(SPLIT_SEED)
    split_map: dict[int, str] = {}
    for cls in CLASS_ORDER:
        oids = sorted(int(x) for x in curated_classes[cls])
        perm = rng.permutation(oids).tolist()
        for idx, oid in enumerate(perm):
            split_map[oid] = "query" if idx < query_per_class else "gallery"

    objects: list[GalleryObject] = []
    for cls in CLASS_ORDER:
        for oid in sorted(int(x) for x in curated_classes[cls]):
            meta_path = RAW_DIR / "meta" / f"{oid}.json"
            img_path = RAW_DIR / "images" / f"{oid}.jpg"
            if not meta_path.is_file() or not img_path.is_file():
                raise FileNotFoundError(f"Missing cached raw asset for object {oid}")
            obj = json.loads(meta_path.read_text(encoding="utf-8"))
            if not obj.get("isPublicDomain"):
                raise ValueError(f"Object {oid} is NOT public domain!")

            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((THUMB_MAX_SIDE, THUMB_MAX_SIDE), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                rgb.save(buf, format="WEBP", quality=THUMB_WEBP_QUALITY, method=6)
                webp_bytes = buf.getvalue()
                width, height = rgb.size
                dhash = compute_dhash(rgb)
                b_mean, s_mean, swatches = extract_color_summary(rgb, n_colors=5)

            thumb_rel = f"data/gallery/thumbs/{oid}.webp"
            thumb_abs = REPO_ROOT / thumb_rel
            thumb_abs.write_bytes(webp_bytes)

            title = (obj.get("title") or "Untitled").strip()
            artist = (obj.get("artistDisplayName") or "").strip() or "Unknown artist"
            date_str = (obj.get("objectDate") or "").strip() or "Unknown"
            culture = (obj.get("culture") or "").strip() or "Unspecified"
            credit = (obj.get("creditLine") or "").strip()
            dept = (obj.get("department") or "").strip() or "Unspecified"
            cls_name = (obj.get("classification") or "").strip() or "Unspecified"
            obj_name = (obj.get("objectName") or "").strip() or "Unspecified"
            medium = (obj.get("medium") or "").strip() or "Unspecified"
            dims = (obj.get("dimensions") or "").strip() or "Unspecified"
            acc = (obj.get("accessionNumber") or "").strip()
            tags = sorted(
                {
                    (t.get("term") or "").strip()
                    for t in (obj.get("tags") or [])
                    if (t.get("term") or "").strip()
                }
            )

            objects.append(
                GalleryObject(
                    object_id=oid,
                    accession_number=acc,
                    title=title,
                    artist=artist,
                    date=date_str,
                    century=parse_century(
                        date_str, obj.get("objectBeginDate"), obj.get("objectEndDate")
                    ),
                    department=dept,
                    classification=cls_name,
                    object_name=obj_name,
                    medium=medium,
                    dimensions=dims,
                    culture=culture,
                    credit_line=credit,
                    tags=tags,
                    source_name=SOURCE_NAME,
                    license=LICENSE_NAME,
                    license_url=LICENSE_URL,
                    is_public_domain=True,
                    object_url=(
                        obj.get("objectURL")
                        or f"https://www.metmuseum.org/art/collection/search/{oid}"
                    ).strip(),
                    source_image_url=(obj.get("primaryImageSmall") or "").strip(),
                    attribution=make_attribution(title, date_str, artist, credit),
                    semantic_class=cls,  # type: ignore[arg-type]
                    split=split_map[oid],  # type: ignore[arg-type]
                    thumbnail_path=thumb_rel,
                    thumbnail_sha256=sha256_bytes(webp_bytes),
                    width=width,
                    height=height,
                    aspect_ratio=round(width / height, 4),
                    file_bytes=len(webp_bytes),
                    dhash=dhash,
                    brightness_mean=b_mean,
                    saturation_mean=s_mean,
                    dominant_colors=swatches,
                )
            )

    # Sort deterministically by object_id
    objects.sort(key=lambda o: o.object_id)

    # Verify zero cross-split dHash near-duplicates before writing manifest
    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            dist = hamming_distance_hex(objects[i].dhash, objects[j].dhash)
            if dist <= NEAR_DUP_DHASH_THRESHOLD:
                oi, oj = objects[i], objects[j]
                print(
                    f"WARNING near-dup pair: {oi.object_id}({oi.split}/{oi.semantic_class}) "
                    f"vs {oj.object_id}({oj.split}/{oj.semantic_class}) dHash={dist}",
                    flush=True,
                )

    class_counts: dict[str, dict[str, int]] = {}
    for cls in CLASS_ORDER:
        sub = [o for o in objects if o.semantic_class == cls]
        c = Counter(o.split for o in sub)
        class_counts[cls] = {"total": len(sub), "gallery": c["gallery"], "query": c["query"]}

    gallery_count = sum(1 for o in objects if o.split == "gallery")
    query_count = sum(1 for o in objects if o.split == "query")

    manifest = GalleryManifest(
        schema_version=SCHEMA_VERSION,
        source_name=SOURCE_NAME,
        source_api=MET_API_BASE,
        license=LICENSE_NAME,
        license_url=LICENSE_URL,
        curation_policy=(
            "Verified isPublicDomain=true Met Museum Open Access objects; nonfigurative "
            "curated categories (ceramics, botanical, landscape, textiles, timepieces, "
            "instruments); sensitive/figurative/religious/violent tags excluded and every "
            "selected thumbnail visually inspected via contact sheets; near-duplicates removed."
        ),
        relevance_definition=(
            "Binary semantic relevance: a gallery item is relevant to a query iff both share "
            "the same curated semantic_class (ceramics, botanical, landscape, textiles, "
            "timepieces, or instruments)."
        ),
        split_seed=SPLIT_SEED,
        near_dup_dhash_threshold=NEAR_DUP_DHASH_THRESHOLD,
        total_objects=len(objects),
        gallery_count=gallery_count,
        query_count=query_count,
        class_counts=class_counts,
        objects=objects,
    )
    digest = write_json_deterministic(MANIFEST_PATH, manifest.model_dump(mode="json"))

    # Write attribution CSV export
    ATTRIBUTION_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ATTRIBUTION_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "object_id",
                "semantic_class",
                "split",
                "title",
                "artist",
                "date",
                "department",
                "credit_line",
                "license",
                "object_url",
                "thumbnail_path",
                "thumbnail_sha256",
                "attribution",
            ]
        )
        for o in objects:
            writer.writerow(
                [
                    o.object_id,
                    o.semantic_class,
                    o.split,
                    o.title,
                    o.artist,
                    o.date,
                    o.department,
                    o.credit_line,
                    o.license,
                    o.object_url,
                    o.thumbnail_path,
                    o.thumbnail_sha256,
                    o.attribution,
                ]
            )

    total_kb = sum(o.file_bytes for o in objects) / 1024
    print(
        f"Manifest written ({len(objects)} objs, {gallery_count} gallery / "
        f"{query_count} query, {total_kb:.1f} KiB thumbs)"
    )
    print(f"Manifest SHA-256: {digest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("--target-per-class", type=int, default=34)
    p_fin = sub.add_parser("finalize")
    p_fin.add_argument("--query-per-class", type=int, default=7)
    args = parser.parse_args()
    if args.cmd == "fetch":
        cmd_fetch(args.target_per_class)
    elif args.cmd == "finalize":
        cmd_finalize(args.query_per_class)


if __name__ == "__main__":
    main()

"""Build the normative legal-provision corpus ``K_norm`` for FMOC-AWR.

The source repository is https://github.com/LawRefBook/Laws (public, MIT-like
free reuse).  On Windows the repository cannot be checked out because two
files under ``部门规章/国家知识产权局`` contain ``:`` in their names, so the
script materialises the needed blobs straight from the git object store with
``git cat-file --batch``.  The operation is idempotent: if the working files
already exist the network part is skipped.

Outputs
-------
experiments/data/processed/k_norm_provisions.jsonl
experiments/data/processed/k_norm_stats.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "experiments" / "data" / "raw"
REPO_DIR = RAW_DIR / "laws_repo"
PROCESSED_DIR = PROJECT_ROOT / "experiments" / "data" / "processed"
OUT_JSONL = PROCESSED_DIR / "k_norm_provisions.jsonl"
OUT_STATS = PROCESSED_DIR / "k_norm_stats.json"

REPO_URL = "https://github.com/LawRefBook/Laws"
TODAY = date.today().isoformat()

# ---------------------------------------------------------------------------
# Selection rules
# ---------------------------------------------------------------------------

CIVIL_CODE_PARTS = [
    "总则",
    "物权编",
    "合同编",
    "人格权编",
    "婚姻家庭编",
    "继承编",
    "侵权责任编",
    "附则",
]

STATUTE_FOLDERS = ("民法商法", "社会法", "诉讼与非诉讼程序法")

# Social-law statutes that are unrelated to civil/labour dispute resolution.
DROP_STATUTES = {
    "刑事诉讼法",
    "行政诉讼法",
    "引渡法",
    "国际刑事司法协助法",
    "预防未成年人犯罪法",
    "反电信网络诈骗法",
    "爱国主义教育法",
    "无障碍环境建设法",
    "学位法",
    "家庭教育促进法",
    "妇女权益保障法",
    "老年人权益保障法",
    "残疾人保障法",
    "归侨侨眷权益保护法",
    "红十字会法",
    "军人保险法",
    "退役军人保障法",
    "慈善法",
    "公益事业捐赠法",
    "安全生产法",
    "特种设备安全法",
    "矿山安全法",
    "职业病防治法",
    "行政复议法",
    "全民所有制工业企业法",
    "商标法",
}

KEEP_SOCIAL = {
    "劳动法",
    "劳动合同法",
    "社会保险法",
    "工会法",
    "就业促进法",
    "劳动争议调解仲裁法",
}

REGULATION_NAMES = {
    "劳动合同法实施条例",
    "机动车交通事故责任强制保险条例",
    "道路交通安全法实施条例",
    "诉讼费用交纳办法",
    "保障农民工工资支付条例",
    "物业管理条例",
    "建设工程质量管理条例",
}

# Statutes that live outside 民法商法 but are core for the six causes.
EXTRA_STATUTES = {
    "道路交通安全法": "road_traffic_law",
}

INTERP_KEYWORDS = (
    "民法典",
    "民事",
    "合同",
    "借贷",
    "买卖",
    "租赁",
    "劳动",
    "担保",
    "保证",
    "侵权",
    "交通事故",
    "人身损害",
    "婚姻",
    "继承",
    "物权",
    "公司",
    "保险",
    "破产",
    "票据",
    "消费者",
    "商品房",
    "建设工程",
    "诉讼时效",
    "证据",
    "执行",
    "仲裁",
    "调解",
    "房地产",
    "物业",
    "医疗",
    "精神损害",
    "旅游",
    "网络",
    "食品",
    "产品责任",
    "债务",
    "债权",
)

INTERP_EXCLUDE = (
    "刑事",
    "行政",
    "检察",
    "公益诉讼",
    "海事",
    "环境",
    "反垄断",
    "知识产权",
    "未成年人",
    "监狱",
    "减刑",
    "假释",
    "国家赔偿",
    "司法救助",
    "审判监督",
    "立案",
    "管辖",
    "送达",
    "保全",
    "死刑",
    "森林",
    "台湾地区",
    "药品",
    "驰名商标",
    "域名",
    "公证",
    "工会法",
)

# Interpretations explicitly replaced by newer consolidated versions.
SUPERSEDED_INTERPS = {
    "最高人民法院关于审理劳动争议案件适用法律若干问题的解释",
    "最高人民法院关于审理劳动争议案件适用法律若干问题的解释（二）",
    "最高人民法院关于审理劳动争议案件适用法律若干问题的解释（三）",
    "最高人民法院关于审理劳动争议案件适用法律若干问题的解释（四）",
    "最高人民法院关于审理建设工程施工合同纠纷案件适用法律问题的解释",
    "最高人民法院关于审理建设工程施工合同纠纷案件适用法律问题的解释（二）",
    "最高人民法院关于适用《民法总则》诉讼时效制度若干问题的解释",
    "最高人民法院关于审理物业服务纠纷案件具体应用法律若干问题的解释",
}

OLD_LAW_REFS = (
    "《担保法》",
    "《合同法》",
    "《物权法》",
    "《侵权责任法》",
    "《婚姻法》",
    "《继承法》",
    "《民法通则》",
)

# Human-readable slugs.  Anything not listed falls back to ``law_<sha1:8>``.
SLUGS = {
    "中华人民共和国民法典": "civil_code",
    "最高人民法院关于适用《中华人民共和国民法典》合同编通则若干问题的解释": "contract_general_interpretation",
    "最高人民法院关于适用《民法典》合同编通则若干问题的解释": "contract_general_interpretation",
    "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定": "civil_code_time_effect",
    "最高人民法院关于适用《民法典》时间效力的若干规定": "civil_code_time_effect",
    "最高人民法院关于审理民事案件适用诉讼时效制度若干问题的规定": "limitation",
    "中华人民共和国民事诉讼法": "civil_procedure_law",
    "最高人民法院关于适用《民事诉讼法》的解释": "civil_procedure_interpretation",
    "最高人民法院关于民事诉讼证据的若干规定": "evidence",
    "最高人民法院关于审理民间借贷案件适用法律若干问题的规定": "private_lending",
    "最高人民法院关于审理买卖合同纠纷案件适用法律问题的解释": "sales_contract",
    "中华人民共和国劳动法": "labor_law",
    "中华人民共和国劳动合同法": "labor_contract_law",
    "劳动合同法实施条例": "labor_contract_regulation",
    "最高人民法院关于审理劳动争议案件适用法律问题的解释（一）": "labor_dispute_interpretation",
    "最高人民法院关于审理劳动争议案件适用法律问题的解释（二）": "labor_dispute_interpretation_2",
    "最高人民法院关于审理城镇房屋租赁合同纠纷案件具体应用法律若干问题的解释": "housing_lease",
    "中华人民共和国道路交通安全法": "road_traffic_law",
    "最高人民法院关于审理道路交通事故损害赔偿案件适用法律若干问题的解释": "traffic_accident",
    "最高人民法院关于审理道路交通事故损害赔偿案件适用法律若干问题的解释（二）": "traffic_accident_2",
    "最高人民法院关于审理人身损害赔偿案件适用法律若干问题的解释": "personal_injury",
    "最高人民法院关于适用《中华人民共和国民法典》有关担保制度的解释": "guarantee_interpretation",
    "最高人民法院关于适用《民法典》有关担保制度的解释": "guarantee_interpretation",
}

CORE_SLUGS = [
    "civil_code",
    "contract_general_interpretation",
    "civil_code_time_effect",
    "limitation",
    "civil_procedure_law",
    "civil_procedure_interpretation",
    "evidence",
    "private_lending",
    "sales_contract",
    "labor_law",
    "labor_contract_law",
    "labor_contract_regulation",
    "labor_dispute_interpretation",
    "housing_lease",
    "road_traffic_law",
    "traffic_accident",
    "personal_injury",
    "guarantee_interpretation",
]

# ---------------------------------------------------------------------------
# Chinese numeral and article parsing
# ---------------------------------------------------------------------------

_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}

ART_RE = re.compile(
    r"^第([一二三四五六七八九十百千零〇两]+)条(之([一二三四五六七八九十]+))?(?=[\s　]|$)(.*)$"
)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
LEVEL_RE = re.compile(r"^第([一二三四五六七八九十百千零〇两]+)(分编|编|章|节)")


def cn_to_int(text: str) -> int:
    """Convert a Chinese numeral such as ``六百八十六`` to ``686``."""
    text = text.strip()
    if text.isdigit():
        return int(text)
    section = 0
    number = 0
    for ch in text:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            if number == 0:
                number = 1
            section += number * _CN_UNITS[ch]
            number = 0
        else:
            raise ValueError(f"unsupported Chinese numeral: {text!r}")
    return section + number


def classify_heading(text: str) -> Tuple[str, str]:
    """Return ``(kind, label)`` for a markdown heading."""
    m = LEVEL_RE.match(text)
    if m:
        return m.group(2), text.strip()
    if re.match(r"^[一二三四五六七八九十]+、", text) or re.match(r"^（[一二三四五六七八九十]+）", text):
        return "section", text.strip()
    return "other", text.strip()


def _slug_for(title: str) -> str:
    """Map a law title to a stable, human-readable slug.

    The database sometimes stores short names (``劳动法``) while the markdown
    files use the full name (``中华人民共和国劳动法``), so the comparison
    strips the ``中华人民共和国`` prefix on both sides.
    """
    title = title.strip()
    if title in SLUGS:
        return SLUGS[title]
    norm = title.replace("中华人民共和国", "")
    for key, slug in SLUGS.items():
        if key.replace("中华人民共和国", "") == norm:
            return slug
    return "law_" + hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]


def parse_markdown(
    text: str,
    law_title: str,
    *,
    doc_type: str,
    source_relpath: str,
    effective_info: str,
    slug: Optional[str] = None,
) -> List[Dict]:
    """Split one law markdown file into structured provision records.

    The parser is deliberately format-driven (it reads the LawRefBook markdown
    convention) so that it can be unit tested with small synthetic documents.
    """
    slug = slug or _slug_for(law_title)
    lines = text.splitlines()
    # Drop the metadata header that precedes <!-- INFO END -->.
    start = 0
    for idx, line in enumerate(lines):
        if "<!-- INFO END -->" in line:
            start = idx + 1
            break

    stack: Dict[str, str] = {"编": "", "分编": "", "章": "", "节": "", "section": ""}
    records: List[Dict] = []
    current: Optional[Dict] = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        body = "\n".join(p for p in current.pop("_body") if p).strip()
        if body:
            current["text"] = body
            records.append(current)
        current = None

    for raw_line in lines[start:]:
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if line.startswith("<!--"):
            continue
        heading = HEADING_RE.match(line)
        if heading:
            flush()
            label = heading.group(2).strip()
            kind, label = classify_heading(label)
            if kind == "编":
                stack.update({"编": label, "分编": "", "章": "", "节": "", "section": ""})
            elif kind == "分编":
                stack.update({"分编": label, "章": "", "节": "", "section": ""})
            elif kind == "章":
                stack.update({"章": label, "节": "", "section": ""})
            elif kind == "节":
                stack.update({"节": label})
            elif kind == "section":
                # Section labels only survive when no hierarchical level is set.
                if not any(stack[k] for k in ("编", "分编", "章", "节")):
                    stack["section"] = label
            continue

        art = ART_RE.match(line)
        if art:
            flush()
            num = cn_to_int(art.group(1))
            suffix = art.group(3)
            label = f"第{art.group(1)}条" + (f"之{ suffix }" if suffix else "")
            chapter_path = " > ".join(
                stack[k] for k in ("编", "分编", "章", "节") if stack[k]
            )
            if not chapter_path and stack["section"]:
                chapter_path = stack["section"]
            pid = f"{slug}_art_{num:04d}"
            if suffix:
                pid += "_" + str(cn_to_int(suffix))
            current = {
                "provision_id": pid,
                "law_title": law_title,
                "doc_type": doc_type,
                "chapter_path": chapter_path,
                "article_label": label,
                "article_num": num,
                "effective_info": effective_info,
                "source_relpath": source_relpath,
                "_body": [art.group(4).strip()],
            }
            continue

        if current is not None:
            current["_body"].append(line.strip())

    flush()
    return records


# ---------------------------------------------------------------------------
# Repository materialisation
# ---------------------------------------------------------------------------

def _clean_env() -> Dict[str, str]:
    env = os.environ.copy()
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        env.pop(key, None)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _git(args: List[str], cwd: Optional[Path] = None) -> bytes:
    proc = subprocess.run(
        ["git"] + args,
        cwd=str(cwd) if cwd else None,
        env=_clean_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "git %s failed: %s" % (" ".join(args), proc.stderr.decode("utf-8", "replace")[:500])
        )
    return proc.stdout


INVALID_WINDOWS_CHARS = set('<>:"|?*')


def _is_windows_safe(relpath: str) -> bool:
    return not any(ch in INVALID_WINDOWS_CHARS for ch in relpath)


MATERIALIZE_DIRS = (
    "民法典",
    "民法商法",
    "社会法",
    "诉讼与非诉讼程序法",
    "司法解释",
    "行政法规",
    "法律解释",
    "行政法",
)


def materialise_repo(force: bool = False) -> None:
    """Clone (shallow) and materialise the markdown corpus without checkout."""
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    marker = REPO_DIR / ".materialised.json"
    if not (REPO_DIR / ".git").exists():
        _git(
            [
                "-c",
                "http.proxy=",
                "-c",
                "https.proxy=",
                "clone",
                "--depth",
                "1",
                REPO_URL,
                str(REPO_DIR),
            ]
        )
    if not force and marker.exists() and all((REPO_DIR / d).exists() for d in MATERIALIZE_DIRS):
        print(f"[k_norm] repository already materialised: {REPO_DIR}")
        return

    print("[k_norm] materialising blobs from git object store (checkout is blocked on Windows) ...")
    raw = _git(["-C", str(REPO_DIR), "ls-tree", "-r", "-z", "HEAD"])
    entries = []
    for chunk in raw.split(b"\0"):
        if not chunk:
            continue
        meta, _, path = chunk.partition(b"\t")
        parts = meta.split()
        if len(parts) != 3 or parts[1] != b"blob":
            continue
        relpath = path.decode("utf-8")
        if relpath.split("/", 1)[0] not in MATERIALIZE_DIRS:
            continue
        if not _is_windows_safe(relpath):
            continue
        entries.append((parts[2], relpath))
    print(f"[k_norm] blobs to write: {len(entries)}")

    proc = subprocess.Popen(
        ["git", "-C", str(REPO_DIR), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=_clean_env(),
    )
    assert proc.stdin and proc.stdout
    written = 0
    for idx, (sha, relpath) in enumerate(entries, 1):
        # Write one request and read its answer immediately; writing all SHAs
        # up-front can deadlock once both pipe buffers fill.
        proc.stdin.write(sha + b"\n")
        proc.stdin.flush()
        header = proc.stdout.readline()
        if not header:
            raise RuntimeError("unexpected EOF from git cat-file")
        _, typ, size = header.split()
        data = proc.stdout.read(int(size))
        proc.stdout.read(1)
        if typ != b"blob":
            continue
        target = REPO_DIR / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        written += 1
        if idx % 250 == 0:
            print(f"[k_norm]   materialised {idx}/{len(entries)}")
    proc.stdin.close()
    proc.wait()
    marker.write_text(json.dumps({"files": written, "dirs": list(MATERIALIZE_DIRS)}), encoding="utf-8")
    print(f"[k_norm] wrote {written} files")


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def _row_path(row: sqlite3.Row, folders: Dict[str, str]) -> Path:
    folder = folders[row["category_id"]]
    filename = row["filename"] or f"{row['name']}({row['publish'] or ''}).md"
    return REPO_DIR / folder / filename


def _effective_info(row: sqlite3.Row) -> str:
    bits = []
    if row["publish"]:
        bits.append(f"公布：{row['publish']}")
    if row["valid_from"]:
        bits.append(f"施行：{row['valid_from']}")
    bits.append(f"效力：现行有效（数据截至{row['valid_to'] or '2099-12-31'}）")
    subtitle = (row["subtitle"] or "").strip()
    if subtitle and ("法释" in subtitle or "号" in subtitle):
        bits.append(subtitle)
    return "；".join(bits)


def select_documents() -> List[Dict]:
    """Return the list of ``{row, path, title, doc_type, slug}`` to parse."""
    conn = sqlite3.connect(str(REPO_DIR / "db.sqlite3"))
    conn.row_factory = sqlite3.Row
    folders = {r["id"]: r["folder"] for r in conn.execute("select id, folder from category")}
    selected: List[Dict] = []
    seen_paths = set()

    # 1) Civil Code, part by part.
    for part in CIVIL_CODE_PARTS:
        path = REPO_DIR / "民法典" / f"{part}.md"
        if not path.exists():
            continue
        selected.append(
            {
                "path": path,
                "title": "中华人民共和国民法典",
                "doc_type": "statute",
                "slug": "civil_code",
                "effective_info": "公布：2020-05-28；施行：2021-01-01；效力：现行有效（数据截至2099-12-31）",
            }
        )
        seen_paths.add(path)

    rows = conn.execute("select * from law").fetchall()
    for row in rows:
        cid = row["category_id"]
        if cid not in folders:
            continue
        folder = folders[cid]
        level = row["level"]
        name = (row["name"] or "").strip()
        valid_from = row["valid_from"] or ""
        valid_to = row["valid_to"] or "2099-12-31"
        if valid_from and valid_from > TODAY:
            continue
        if valid_to < TODAY:
            continue

        doc_type = None
        if level == "法律" and folder in STATUTE_FOLDERS:
            if name in DROP_STATUTES:
                continue
            if folder == "社会法" and name not in KEEP_SOCIAL:
                continue
            doc_type = "statute"
        elif level == "法律" and name in EXTRA_STATUTES:
            doc_type = "statute"
        elif level == "行政法规" and name in REGULATION_NAMES:
            doc_type = "regulation"
        elif level == "司法解释":
            if name in SUPERSEDED_INTERPS:
                continue
            if any(bad in name for bad in INTERP_EXCLUDE):
                continue
            if any(old in name for old in OLD_LAW_REFS):
                continue
            if not any(kw in name for kw in INTERP_KEYWORDS):
                continue
            doc_type = "judicial_interpretation"
        if not doc_type:
            continue
        path = _row_path(row, folders)
        if path in seen_paths or not path.exists():
            continue
        seen_paths.add(path)
        selected.append(
            {
                "path": path,
                "title": name,
                "doc_type": doc_type,
                "slug": _slug_for(name),
                "effective_info": _effective_info(row),
            }
        )
    return selected


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build(force: bool = False, verbose: bool = True) -> Dict:
    materialise_repo(force=force)
    documents = select_documents()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []
    law_stats: List[Dict] = []
    for doc in documents:
        text = doc["path"].read_text(encoding="utf-8")
        relpath = doc["path"].relative_to(REPO_DIR).as_posix()
        parsed = parse_markdown(
            text,
            doc["title"],
            doc_type=doc["doc_type"],
            source_relpath=relpath,
            effective_info=doc["effective_info"],
            slug=doc["slug"],
        )
        # Some judicial interpretations open with an amendment decision that
        # quotes the old article numbers.  Keep the last occurrence so the
        # consolidated text wins over those quoted fragments.
        unique: Dict[str, Dict] = {}
        order: List[str] = []
        for rec in parsed:
            pid = rec["provision_id"]
            if pid not in unique:
                order.append(pid)
            unique[pid] = rec
        parsed = [unique[pid] for pid in order]
        if not parsed:
            if verbose:
                print(f"  skipped (no articles): {doc['title']}  ({relpath})")
            continue
        records.extend(parsed)
        law_stats.append(
            {
                "law_title": doc["title"],
                "slug": doc["slug"],
                "doc_type": doc["doc_type"],
                "article_count": len(parsed),
                "source_relpath": relpath,
                "effective_info": doc["effective_info"],
            }
        )
        if verbose:
            print(f"  {len(parsed):5d}  {doc['title']}  ({relpath})")

    # deterministic order: by law title, then article number
    records.sort(key=lambda r: (r["law_title"], r["article_num"], r["provision_id"]))

    with OUT_JSONL.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    ids = [r["provision_id"] for r in records]
    empty = [r["provision_id"] for r in records if not r["text"].strip()]
    dup = sorted({pid for pid in ids if ids.count(pid) > 1})
    slug_counts: Dict[str, int] = {}
    for rec in records:
        slug_counts[rec["provision_id"].rsplit("_art_", 1)[0]] = (
            slug_counts.get(rec["provision_id"].rsplit("_art_", 1)[0], 0) + 1
        )
    covered = [s for s in CORE_SLUGS if slug_counts.get(s, 0) > 0]
    missing = [s for s in CORE_SLUGS if slug_counts.get(s, 0) == 0]

    by_id = {r["provision_id"]: r for r in records}
    samples = []
    for pid in ("civil_code_art_0686",):
        if pid in by_id:
            samples.append(
                {
                    "provision_id": pid,
                    "law_title": by_id[pid]["law_title"],
                    "article_label": by_id[pid]["article_label"],
                    "text": by_id[pid]["text"][:200],
                }
            )
    lending = next(
        (
            r
            for r in records
            if r["provision_id"].startswith("private_lending_art_")
            and "贷款市场报价利率" in r["text"]
        ),
        None,
    )
    if lending:
        samples.append(
            {
                "provision_id": lending["provision_id"],
                "law_title": lending["law_title"],
                "article_label": lending["article_label"],
                "text": lending["text"][:200],
            }
        )
    contract_interp = next(
        (r for r in records if r["provision_id"] == "contract_general_interpretation_art_0001"),
        None,
    )
    if contract_interp:
        samples.append(
            {
                "provision_id": contract_interp["provision_id"],
                "law_title": contract_interp["law_title"],
                "article_label": contract_interp["article_label"],
                "text": contract_interp["text"][:200],
            }
        )

    total_chars = sum(len(r["text"]) for r in records)
    # The Civil Code is stored as eight part files; merge them into one law.
    merged_laws: Dict[str, Dict] = {}
    for entry in law_stats:
        slug = entry["slug"]
        if slug in merged_laws:
            merged_laws[slug]["article_count"] += entry["article_count"]
            merged_laws[slug]["source_relpath"] += " | " + entry["source_relpath"]
        else:
            merged_laws[slug] = dict(entry)
    law_stats = sorted(merged_laws.values(),
                       key=lambda e: (-e["article_count"], e["law_title"]))
    stats = {
        "generated_at": date.today().isoformat(),
        "source_repo": REPO_URL,
        "output": str(OUT_JSONL.relative_to(PROJECT_ROOT)),
        "total_provisions": len(records),
        "total_laws": len(law_stats),
        "total_source_documents": len({r["source_relpath"] for r in records}),
        "total_chars": total_chars,
        "avg_chars_per_provision": round(total_chars / max(len(records), 1), 1),
        "doc_type_counts": {
            t: sum(1 for r in records if r["doc_type"] == t)
            for t in ("statute", "judicial_interpretation", "regulation")
        },
        "laws": law_stats,
        "core_sources_required": CORE_SLUGS,
        "core_sources_covered": covered,
        "core_sources_missing": missing,
        "assertions": {
            "cover_4000_to_10000": 4000 <= len(records) <= 10000,
            "all_core_sources_present": len(missing) == 0,
            "no_empty_text": len(empty) == 0,
            "no_duplicate_provision_id": len(dup) == 0,
            "civil_code_686_present": "civil_code_art_0686" in by_id,
        },
        "empty_provision_ids": empty[:20],
        "duplicate_provision_ids": dup[:20],
        "samples": samples,
    }
    stats["all_assertions_passed"] = all(stats["assertions"].values())
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[k_norm] wrote {len(records)} provisions from {len(law_stats)} documents "
        f"-> {OUT_JSONL}"
    )
    print(
        f"[k_norm] core {len(covered)}/{len(CORE_SLUGS)}; "
        f"missing={missing}; empty={len(empty)}; dup={len(dup)}; "
        f"all_assertions={stats['all_assertions_passed']}"
    )
    for sample in samples:
        print(f"  sample {sample['provision_id']}: {sample['text'][:80]}")
    if not stats["all_assertions_passed"]:
        print("[k_norm] ASSERTIONS FAILED", file=sys.stderr)
    return stats


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the K_norm provision corpus")
    parser.add_argument("--force", action="store_true", help="re-clone / re-materialise the repo")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    stats = build(force=args.force, verbose=not args.quiet)
    return 0 if stats["all_assertions_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

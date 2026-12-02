"""Preprocess the AMI Meeting Corpus into a structured dialogue act dataset.

Reads human-annotated dialogue act XML files (*.dialog-act.xml), resolves word
references against words/*.words.xml, maps label IDs via ontologies/da-types.xml,
sorts utterances chronologically per meeting, and attaches up to two preceding
non-overlapping utterances as conversational context.
"""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

NITE_NS = "http://nite.sourceforge.net/"
NITE_ID = f"{{{NITE_NS}}}id"

RAW_AMI_DIR = Path("data/raw/v2_datasets/ami")
DIALOGUE_ACTS_DIR = RAW_AMI_DIR / "dialogueActs"
WORDS_DIR = RAW_AMI_DIR / "words"
ONTOLOGY_PATH = RAW_AMI_DIR / "ontologies" / "da-types.xml"

OUTPUT_DIR = Path("data/processed/v2/ami")
OUTPUT_CSV = OUTPUT_DIR / "ami_dialogue_acts.csv"
OUTPUT_REPORT = OUTPUT_DIR / "ami_preprocessing_report.json"

CSV_COLUMNS = [
    "meeting_id",
    "speaker_id",
    "dialogue_act_id",
    "start_time",
    "end_time",
    "text",
    "label_id",
    "label",
    "previous_utterance_1",
    "previous_utterance_2",
]

RANGE_RE = re.compile(r"^id\(([^)]+)\)\.\.id\(([^)]+)\)$")
SINGLE_RE = re.compile(r"^id\(([^)]+)\)$")
DA_HREF_RE = re.compile(r"#id\(([^)]+)\)$")


@dataclass
class WordToken:
    """Represents a single element from an AMI *.words.xml file."""

    element_id: str
    tag: str
    text: str
    is_punc: bool
    start_time: Optional[float]
    end_time: Optional[float]


def parse_float(value: Optional[str]) -> Optional[float]:
    """Safely parse a float attribute from XML."""
    if value is None or value.strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_da_ontology(ontology_path: Path) -> Dict[str, Dict[str, str]]:
    """Load dialogue act label definitions from ontologies/da-types.xml."""
    if not ontology_path.exists():
        raise FileNotFoundError(f"Ontology file not found: {ontology_path}")

    tree = ET.parse(ontology_path)
    root = tree.getroot()

    ontology: Dict[str, Dict[str, str]] = {}
    for elem in root.iter("da-type"):
        da_id = elem.attrib.get(NITE_ID)
        gloss = elem.attrib.get("gloss")
        name = elem.attrib.get("name")
        if da_id and gloss:
            ontology[da_id] = {
                "name": name or "",
                "gloss": gloss,
            }
    return ontology


def load_words_file(
    words_path: Path,
    cache: Dict[str, Tuple[List[WordToken], Dict[str, int]]],
) -> Tuple[List[WordToken], Dict[str, int]]:
    """Parse and cache a *.words.xml file as an ordered token list and ID index."""
    key = str(words_path)
    if key in cache:
        return cache[key]

    tree = ET.parse(words_path)
    root = tree.getroot()

    tokens: List[WordToken] = []
    id_to_idx: Dict[str, int] = {}

    for elem in root:
        elem_id = elem.attrib.get(NITE_ID, "")
        tag = elem.tag.split("}")[-1]
        text = (elem.text or "").strip()
        is_punc = elem.attrib.get("punc", "").lower() == "true"
        start_time = parse_float(elem.attrib.get("starttime"))
        end_time = parse_float(elem.attrib.get("endtime"))

        if elem_id:
            id_to_idx[elem_id] = len(tokens)
        tokens.append(
            WordToken(
                element_id=elem_id,
                tag=tag,
                text=text,
                is_punc=is_punc,
                start_time=start_time,
                end_time=end_time,
            )
        )

    cache[key] = (tokens, id_to_idx)
    return tokens, id_to_idx


def reconstruct_text(tokens: List[WordToken]) -> str:
    """Reconstruct utterance text from word tokens, attaching punctuation cleanly."""
    parts: List[str] = []
    for tok in tokens:
        if tok.tag != "w" or not tok.text:
            continue
        if tok.is_punc:
            if parts:
                parts[-1] = f"{parts[-1]}{tok.text}"
            else:
                parts.append(tok.text)
        else:
            parts.append(tok.text)
    return " ".join(parts).strip()


def resolve_word_children(
    children: List[ET.Element],
    words_dir: Path,
    word_cache: Dict[str, Tuple[List[WordToken], Dict[str, int]]],
) -> Tuple[List[WordToken], Optional[str], Optional[str]]:
    """Resolve <nite:child> word references for a dialogue act.

    Returns:
        (resolved_tokens, error_reason, unresolved_ref_detail)
    """
    if not children:
        return [], "missing_word_child", None

    resolved: List[WordToken] = []
    for child in children:
        href = child.attrib.get("href", "").strip()
        if "#" not in href:
            return [], "malformed_word_href", href

        word_filename, fragment = href.split("#", 1)
        words_path = words_dir / word_filename
        if not words_path.exists():
            return [], "missing_words_file", word_filename

        try:
            tokens, id_to_idx = load_words_file(words_path, word_cache)
        except ET.ParseError:
            return [], "malformed_words_xml", word_filename

        range_match = RANGE_RE.match(fragment)
        if range_match:
            start_id, end_id = range_match.group(1), range_match.group(2)
            if start_id not in id_to_idx or end_id not in id_to_idx:
                return [], "unresolved_word_reference", href
            start_idx, end_idx = id_to_idx[start_id], id_to_idx[end_id]
            if start_idx > end_idx:
                return [], "reversed_word_range", href
            resolved.extend(tokens[start_idx : end_idx + 1])
            continue

        single_match = SINGLE_RE.match(fragment)
        if single_match:
            word_id = single_match.group(1)
            if word_id not in id_to_idx:
                return [], "unresolved_word_reference", href
            resolved.append(tokens[id_to_idx[word_id]])
            continue

        return [], "unsupported_word_reference_format", href

    return resolved, None, None


def extract_meeting_and_speaker(filename: str, root: ET.Element) -> Tuple[str, str]:
    """Extract meeting_id and speaker_id from filename or root nite:id."""
    root_id = root.attrib.get(NITE_ID, "")
    source = root_id if "." in root_id else filename
    parts = source.split(".")
    if len(parts) >= 2:
        return parts[0], parts[1]
    return parts[0], ""


def attach_conversational_context(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Sort utterances chronologically per meeting and attach up to 2 prior turns.

    Only utterances that finished at or before the current utterance starts
    (prev.end_time <= curr.start_time) are eligible as context, and context
    never crosses meeting boundaries.
    """
    by_meeting: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for rec in records:
        by_meeting[str(rec["meeting_id"])].append(rec)

    ordered_records: List[Dict[str, object]] = []
    for meeting_id in sorted(by_meeting.keys()):
        meeting_recs = by_meeting[meeting_id]
        meeting_recs.sort(
            key=lambda r: (
                float(r["start_time"]),
                float(r["end_time"]),
                str(r["dialogue_act_id"]),
            )
        )

        for idx, curr in enumerate(meeting_recs):
            curr_start = float(curr["start_time"])
            prev_texts: List[str] = []
            for j in range(idx - 1, -1, -1):
                if float(meeting_recs[j]["end_time"]) <= curr_start:
                    prev_texts.append(str(meeting_recs[j]["text"]))
                    if len(prev_texts) == 2:
                        break

            curr["previous_utterance_1"] = prev_texts[0] if len(prev_texts) >= 1 else ""
            curr["previous_utterance_2"] = prev_texts[1] if len(prev_texts) >= 2 else ""
            ordered_records.append(curr)

    return ordered_records


def process_ami_corpus() -> Dict[str, object]:
    """Run full AMI dialogue act preprocessing and write CSV + JSON report."""
    ontology = load_da_ontology(ONTOLOGY_PATH)
    da_files = sorted(DIALOGUE_ACTS_DIR.glob("*.dialog-act.xml"))

    word_cache: Dict[str, Tuple[List[WordToken], Dict[str, int]]] = {}
    seen_da_ids: set[str] = set()
    records: List[Dict[str, object]] = []

    successfully_processed_files = 0
    failed_files: List[Dict[str, str]] = []
    skipped_reasons: Counter[str] = Counter()
    unresolved_references: List[str] = []
    empty_utterance_count = 0
    duplicate_da_id_count = 0

    for da_file in da_files:
        try:
            tree = ET.parse(da_file)
            root = tree.getroot()
        except ET.ParseError as exc:
            failed_files.append({"file": da_file.name, "reason": f"xml_parse_error: {exc}"})
            continue

        successfully_processed_files += 1
        meeting_id, speaker_id = extract_meeting_and_speaker(da_file.name, root)

        for dact in root:
            if dact.tag.split("}")[-1] != "dact":
                skipped_reasons["non_dact_element"] += 1
                continue

            da_id = dact.attrib.get(NITE_ID, "").strip()
            if not da_id:
                skipped_reasons["missing_dialogue_act_id"] += 1
                continue

            if da_id in seen_da_ids:
                duplicate_da_id_count += 1
                skipped_reasons["duplicate_dialogue_act_id"] += 1
                continue

            pointers = [c for c in dact if c.tag.split("}")[-1] == "pointer"]
            if not pointers:
                skipped_reasons["missing_da_pointer"] += 1
                continue

            da_href = pointers[0].attrib.get("href", "").strip()
            da_match = DA_HREF_RE.search(da_href)
            if not da_match:
                skipped_reasons["malformed_da_pointer"] += 1
                continue

            label_id = da_match.group(1)
            if label_id not in ontology:
                skipped_reasons["unknown_ontology_label"] += 1
                continue

            children = [c for c in dact if c.tag.split("}")[-1] == "child"]
            tokens, err_reason, err_detail = resolve_word_children(
                children, WORDS_DIR, word_cache
            )
            if err_reason is not None:
                skipped_reasons[err_reason] += 1
                if err_detail is not None:
                    unresolved_references.append(f"{da_id}: {err_detail}")
                continue

            text = reconstruct_text(tokens)
            if not text:
                empty_utterance_count += 1
                skipped_reasons["empty_utterance"] += 1
                continue

            start_times = [t.start_time for t in tokens if t.start_time is not None]
            end_times = [t.end_time for t in tokens if t.end_time is not None]
            if not start_times or not end_times:
                skipped_reasons["missing_timestamps"] += 1
                continue

            seen_da_ids.add(da_id)
            records.append(
                {
                    "meeting_id": meeting_id,
                    "speaker_id": speaker_id,
                    "dialogue_act_id": da_id,
                    "start_time": round(min(start_times), 4),
                    "end_time": round(max(end_times), 4),
                    "text": text,
                    "label_id": label_id,
                    "label": ontology[label_id]["gloss"],
                }
            )

    ordered_records = attach_conversational_context(records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(ordered_records)

    label_counts = Counter(str(r["label"]) for r in ordered_records)
    samples_by_label: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for rec in ordered_records:
        lbl = str(rec["label"])
        if len(samples_by_label[lbl]) < 3:
            samples_by_label[lbl].append(
                {
                    "meeting_id": rec["meeting_id"],
                    "speaker_id": rec["speaker_id"],
                    "dialogue_act_id": rec["dialogue_act_id"],
                    "start_time": rec["start_time"],
                    "end_time": rec["end_time"],
                    "text": rec["text"],
                    "label_id": rec["label_id"],
                    "label": rec["label"],
                    "previous_utterance_1": rec["previous_utterance_1"],
                    "previous_utterance_2": rec["previous_utterance_2"],
                }
            )

    report = {
        "total_dialogue_act_files": len(da_files),
        "successfully_processed_files": successfully_processed_files,
        "failed_files": failed_files,
        "total_extracted_utterances": len(ordered_records),
        "number_of_meetings": len({r["meeting_id"] for r in ordered_records}),
        "number_of_unique_labels": len(label_counts),
        "label_distribution": dict(
            sorted(label_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        "missing_or_unresolved_word_references_count": len(unresolved_references),
        "missing_or_unresolved_word_references_sample": unresolved_references[:20],
        "skipped_record_counts_and_reasons": dict(skipped_reasons),
        "empty_utterance_count": empty_utterance_count,
        "duplicate_dialogue_act_id_count": duplicate_da_id_count,
        "sample_records_per_label": dict(sorted(samples_by_label.items())),
    }

    with OUTPUT_REPORT.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def print_summary(report: Dict[str, object]) -> None:
    """Print a concise terminal summary of preprocessing results."""
    print("\nAMI DIALOGUE ACT PREPROCESSING SUMMARY")
    print("=" * 64)
    print(f"Dialogue act files       : {report['successfully_processed_files']} / {report['total_dialogue_act_files']}")
    print(f"Total extracted utterances: {report['total_extracted_utterances']}")
    print(f"Meetings                 : {report['number_of_meetings']}")
    print(f"Unique labels            : {report['number_of_unique_labels']}")
    print(f"Empty utterances skipped : {report['empty_utterance_count']}")
    print(f"Duplicate DA IDs         : {report['duplicate_dialogue_act_id_count']}")
    print(f"Unresolved word refs     : {report['missing_or_unresolved_word_references_count']}")
    print(f"Skipped records          : {report['skipped_record_counts_and_reasons']}")

    print("\nLabel distribution:")
    total = int(report["total_extracted_utterances"]) or 1
    for label, count in report["label_distribution"].items():  # type: ignore[union-attr]
        pct = 100.0 * int(count) / total
        print(f"  {label:<32} {count:>7} ({pct:5.2f}%)")

    print("\nRepresentative examples per label:")
    for label, samples in report["sample_records_per_label"].items():  # type: ignore[union-attr]
        sample = samples[0]
        print(f"  [{label}] ({sample['meeting_id']} {sample['speaker_id']}): {sample['text']}")


if __name__ == "__main__":
    summary_report = process_ami_corpus()
    print_summary(summary_report)

#!/usr/bin/env python3
"""
hakka_json.py - Combine per-song CSV phonetic data with per-verse MusicXML note data
into one JSON file per verse under hakka_json/.
"""

import csv
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

CSV_DIR = Path("../data/expert_real_csv")
XML_DIR = Path("../data/expert_xml")
OUT_DIR = Path("../data/hakka_json")

# Only process songs whose leading number (e.g. "10" in "10_82-2HL-261B...") is <= this.
# Songs above it have not been checked yet. Set to None to process every song.
MAX_SONG_NO = 10


def song_no(prefix):
    """'10_82-2HL-261B山歌比賽記(下)' -> 10 (None if the name has no leading number)."""
    m = re.match(r"^(\d+)_", prefix)
    return int(m.group(1)) if m else None


def song_selected(prefix):
    if MAX_SONG_NO is None:
        return True
    n = song_no(prefix)
    return n is not None and n <= MAX_SONG_NO


def _find_col(fieldnames, starts_with, contains):
    """Find a column name that starts with a prefix and contains a substring."""
    for col in fieldnames:
        if col.startswith(starts_with) and contains in col:
            return col
    return None


def parse_csv(csv_path):
    """Return (meta, lines) where meta is a dict and lines maps line_no -> [char_dict]."""
    lines = defaultdict(list)
    meta = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        s_mid_col = _find_col(cols, "S", "Middle")
        # Some CSVs use the singer's name as the column header instead of "Singer"
        singer_col = "Singer" if "Singer" in cols else cols[2]
        for row in reader:
            if not meta:
                meta = {
                    "singer": row[singer_col],
                    "gender": row["Gender"],
                    "genre": row["Genre"],
                    "year": int(row["Year"]) if row["Year"] else None,
                }
            line_no = int(row["Line_No"])
            lines[line_no].append({
                "char_no": int(row["Char_No"]),
                "char": row["Char"],
                "is_padding": row["Is_Padding"] == "1",
                "sung": {
                    "initial": row["S_Initial"],
                    "final": row["S_Final"],
                    "middle_chinese": row[s_mid_col] if s_mid_col else None,
                    "tone": int(row["S_Tone"]) if row["S_Tone"] else None,
                },
                "original": {
                    "initial": row["O_Initial"],
                    "final": row["O_Final"],
                    "middle_chinese": row["O_Middle Chinese"],
                    "tone": int(row["O_Tone"]) if row["O_Tone"] else None,
                },
                "is_tone_modified": row["Is_Tone_Modified"].strip().lower() == "true",
            })
    return meta, lines


def parse_xml_notes(xml_path):
    """
    Parse MusicXML and return a list of syllable groups.
    Each group: {"lyric": str, "notes": [{"pitch": str|None, "duration": int, "lyric": str|None, "is_grace": bool, "measure": int, "is_tied": bool}]}
    Tied notes are merged into their predecessor (durations summed); the merged note
    carries is_tied=True. Groups are ordered by appearance; each starts at a note with
    a non-empty lyric.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Handle optional XML namespace
    ns = root.tag.split("}")[0].lstrip("{") if root.tag.startswith("{") else ""
    def t(name):
        return f"{{{ns}}}{name}" if ns else name

    raw_notes = []
    divisions = 1  # duration units per quarter note; updated whenever <attributes> changes
    for measure_el in root.iter(t("measure")):
        measure_num = int(measure_el.get("number", 0))
        attr_el = measure_el.find(t("attributes"))
        if attr_el is not None:
            div_el = attr_el.find(t("divisions"))
            if div_el is not None and div_el.text:
                divisions = int(div_el.text)

        cumulative = 0  # duration units elapsed so far in this measure
        for note_el in measure_el.findall(t("note")):
            is_chord = note_el.find(t("chord")) is not None
            is_grace = note_el.find(t("grace")) is not None
            is_rest = note_el.find(t("rest")) is not None

            pitch_el = note_el.find(t("pitch"))
            if pitch_el is not None:
                step = pitch_el.findtext(t("step"), "")
                octave = pitch_el.findtext(t("octave"), "")
                alter_el = pitch_el.find(t("alter"))
                alter = int(float(alter_el.text)) if alter_el is not None and alter_el.text else 0
                suffix = "#" if alter == 1 else "b" if alter == -1 else ""
                pitch = f"{step}{suffix}{octave}"
            else:
                pitch = None

            dur_el = note_el.find(t("duration"))
            duration = int(dur_el.text) if dur_el is not None and dur_el.text else 0

            lyric_el = note_el.find(t("lyric"))
            lyric = None
            if lyric_el is not None:
                text_el = lyric_el.find(t("text"))
                if text_el is not None and text_el.text and text_el.text.strip():
                    lyric = text_el.text.strip()

            tie_stop = any(tie.get("type") == "stop" for tie in note_el.findall(t("tie")))

            beat_position = round(1 + cumulative / divisions, 4)
            duration_beats = round(duration / divisions, 4)
            if not is_chord:
                cumulative += duration

            raw_notes.append({"pitch": pitch, "duration_beats": duration_beats,
                               "lyric": lyric, "is_grace": is_grace, "is_rest": is_rest,
                               "measure": measure_num, "tie_stop": tie_stop,
                               "beat_position": beat_position})

    # Merge tied notes: a tie_stop note with no lyric is absorbed into the preceding note.
    # If a tie_stop note carries its own lyric it is a new syllable onset (cross-syllable
    # tie in the notation), so it is left as a separate entry.
    merged = []
    for n in raw_notes:
        if n["tie_stop"] and n["lyric"] is None and merged and merged[-1]["pitch"] == n["pitch"]:
            merged[-1]["duration_beats"] = round(merged[-1]["duration_beats"] + n["duration_beats"], 4)
            merged[-1]["is_tied"] = True
        else:
            merged.append({"pitch": n["pitch"], "duration_beats": n["duration_beats"],
                           "lyric": n["lyric"], "is_grace": n["is_grace"],
                           "is_rest": n["is_rest"], "measure": n["measure"],
                           "beat_position": n["beat_position"], "is_tied": False})

    # Group into syllables: new group starts at each non-None lyric
    groups = []
    current = None
    for n in merged:
        if n["lyric"] is not None:
            if current is not None:
                groups.append(current)
            current = {
                "lyric": n["lyric"],
                "notes": [{"pitch": n["pitch"], "duration": n["duration_beats"],
                            "is_grace": n["is_grace"], "measure": n["measure"],
                            "Note_Position_in_Bar": n["beat_position"],
                            "is_tied": n["is_tied"]}],
                "trailing_rests": [],
            }
        else:
            if current is not None:
                if n["pitch"] is None:
                    current["trailing_rests"].append({
                        "duration": n["duration_beats"],
                        "measure": n["measure"],
                        "Note_Position_in_Bar": n["beat_position"],
                    })
                else:
                    current["notes"].append({"pitch": n["pitch"], "duration": n["duration_beats"],
                                              "is_grace": n["is_grace"], "measure": n["measure"],
                                              "Note_Position_in_Bar": n["beat_position"],
                                              "is_tied": n["is_tied"]})
    if current is not None:
        groups.append(current)

    return groups


def song_prefix_and_verse(xml_name):
    """'foo_verse_03.xml' -> ('foo', 3), or (None, None) on mismatch."""
    stem = Path(xml_name).stem
    m = re.match(r"^(.+)_verse_(\d+)$", stem)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load all CSV files
    csv_data = {}   # song_prefix -> {line_no: [char_dicts]}
    csv_meta = {}   # song_prefix -> meta dict
    for csv_path in sorted(CSV_DIR.glob("*.csv")):
        prefix = csv_path.stem
        if not song_selected(prefix):
            continue
        meta, lines = parse_csv(csv_path)
        csv_data[prefix] = lines
        csv_meta[prefix] = meta

    ok = skipped = warn = not_selected = 0
    print(f"Processing songs with number <= {MAX_SONG_NO} ({len(csv_data)} CSVs loaded)")

    for xml_path in sorted(XML_DIR.glob("*.xml")):
        prefix, verse_no = song_prefix_and_verse(xml_path.name)
        if prefix is None:
            print(f"[SKIP] unexpected filename: {xml_path.name}")
            skipped += 1
            continue
        if not song_selected(prefix):
            not_selected += 1
            continue
        if prefix not in csv_data:
            print(f"[SKIP] no CSV for: {prefix}")
            skipped += 1
            continue

        char_rows = csv_data[prefix].get(verse_no, [])
        groups = parse_xml_notes(xml_path)

        # Collect all mismatches before deciding whether to write
        mismatches = []
        if len(groups) != len(char_rows):
            mismatches.append(
                f"  syllable count: {len(groups)} XML vs {len(char_rows)} CSV"
            )
        for i in range(min(len(groups), len(char_rows))):
            xml_lyric = groups[i]["lyric"]
            csv_char = char_rows[i]["char"]
            if xml_lyric != csv_char:
                mismatches.append(
                    f"  pos {i+1}: XML='{xml_lyric}'  CSV='{csv_char}'"
                )

        if mismatches:
            print(f"[MISMATCH] {xml_path.name} — skipping:")
            for m in mismatches:
                print(m)
            skipped += 1
            continue

        n_chars = len(char_rows)
        characters = []
        for i, char_row in enumerate(char_rows):
            entry = dict(char_row)
            notes = groups[i]["notes"]
            n_real = sum(1 for n in notes if n["pitch"] is not None)
            is_melismatic = n_real > 1
            entry["is_melismatic"] = is_melismatic

            if i == 0:
                entry["Syllable_Position_in_Phrase"] = "start"
            elif i == n_chars - 1:
                entry["Syllable_Position_in_Phrase"] = "end"
            else:
                entry["Syllable_Position_in_Phrase"] = "middle"

            updated_notes = []
            real_idx = 0
            for note in notes:
                note_entry = dict(note)
                if note["pitch"] is not None:
                    if is_melismatic:
                        if real_idx == 0:
                            note_entry["Note_Position_in_Syllable"] = "start"
                        elif real_idx == n_real - 1:
                            note_entry["Note_Position_in_Syllable"] = "end"
                        else:
                            note_entry["Note_Position_in_Syllable"] = "middle"
                    real_idx += 1
                updated_notes.append(note_entry)
            entry["notes"] = updated_notes
            entry["trailing_rests"] = groups[i]["trailing_rests"]
            characters.append(entry)

        meta = csv_meta[prefix]
        out = {
            "song_id": prefix,
            "verse_no": verse_no,
            "singer": meta["singer"],
            "gender": meta["gender"],
            "genre": meta["genre"],
            "year": meta["year"],
            "characters": characters,
        }

        out_path = OUT_DIR / f"{prefix}_verse_{verse_no:02d}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        ok += 1

    print(f"\nDone: {ok} written, {skipped} skipped (mismatch/no-CSV), "
          f"{not_selected} verses ignored (song number > {MAX_SONG_NO}) → {OUT_DIR}")


if __name__ == "__main__":
    main()

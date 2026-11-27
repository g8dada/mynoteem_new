import sys
import os
from datetime import datetime
import pandas as pd
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout

def get_xml_lyrics(xml_path):
    """Parses MusicXML and returns a list of (lyric, measure_number) tuples."""
    lyrics = []
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for measure in root.findall(".//measure"):
            measure_num = measure.get("number", "?")
            for note in measure.findall(".//note"):
                lyric_text_node = note.find("./lyric/text")
                if lyric_text_node is not None and lyric_text_node.text:
                    lyrics.append((lyric_text_node.text.strip(), measure_num))
    except Exception as e:
        print(f"Error parsing {xml_path}: {e}")
    return lyrics

def verify_alignment(xml_dir, csv_path, song_name):
    # Load CSV
    df = pd.read_csv(csv_path)
    
    # Get unique Line_No to process verse by verse
    line_numbers = sorted(df['Line_No'].unique())
    
    print(f"{'Verse':<10} | {'Status':<15} | {'XML Lyrics vs CSV Lyrics'}")
    print("-" * 80)

    for line_no in line_numbers:
        # 1. Get lyrics from CSV for this Line_No
        csv_lyrics = df[df['Line_No'] == line_no]['Char'].tolist()
        
        # 2. Match with corresponding XML file
        xml_filename = f"{song_name}_verse_{int(line_no):02d}.xml"
        xml_path = os.path.join(xml_dir, xml_filename)
        if not os.path.exists(xml_path):
            print(f"{line_no:<10} | {'Missing File':<15} | {xml_filename} not found.")
            continue
            
        # 3. Get lyrics from XML
        xml_lyrics_with_measures = get_xml_lyrics(xml_path)
        xml_lyrics = [char for char, _ in xml_lyrics_with_measures]
        xml_measure_nums = [m for _, m in xml_lyrics_with_measures]

        # 4. Compare and Visualize
        is_aligned = (xml_lyrics == csv_lyrics)
        status = "MATCHED" if is_aligned else "MISALIGNED"

        # Horizontal visualization
        xml_str = "".join(xml_lyrics)
        csv_str = "".join(csv_lyrics)

        if not is_aligned:
            arrow = ''
            mismatched_measures = []
            for i in range(min(len(xml_lyrics), len(csv_lyrics))):
                if xml_lyrics[i] != csv_lyrics[i]:
                    arrow += '* '
                    mismatched_measures.append(xml_measure_nums[i])
                else:
                    arrow += '  '
            # Also flag measures for any extra XML notes beyond CSV length
            for i in range(len(csv_lyrics), len(xml_lyrics)):
                mismatched_measures.append(xml_measure_nums[i])
            unique_measures = sorted(set(mismatched_measures), key=lambda x: int(x) if str(x).isdigit() else x)
            measures_str = ", ".join(str(m) for m in unique_measures) if unique_measures else "N/A"
            print(f"{line_no:<10} | {status:<15} | XML: {xml_str}")
            print(f"{'':<10} | {'':<15} | CSV: {csv_str}")
            print(f"{'':<10} | {'':<15} |      {arrow}")
            print(f"{'':<10} | {'Diff Details':<15} | XML Count: {len(xml_lyrics)}, CSV Count: {len(csv_lyrics)}")
            print(f"{'':<10} | {'Bad Measures':<15} | Measure(s): {measures_str}")
        else:
            print(f"{line_no:<10} | {status:<15} |")
            
        print("-" * 80)

class Tee:
    """Write to both a file and stdout simultaneously."""
    def __init__(self, file):
        self.file = file
        self.stdout = sys.stdout

    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)

    def flush(self):
        self.file.flush()
        self.stdout.flush()

if __name__ == "__main__":
    # Update these paths to your actual directory and file names
    csv_dir = "../data/expert_real_csv"
    song_list = os.listdir(csv_dir)

    output_path = f"check_results_history/{datetime.now().strftime('%Y%m%d')}_xml_csv_result.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        sys.stdout = Tee(f)
        for song in song_list:
            print(f"Checking {song}...")
            song = song.split('.')[0]
            xml_directory = f"../data/expert_real_xml"
            csv_file_path = f"../data/expert_real_csv/{song}.csv"

            if os.path.exists(csv_file_path):
                verify_alignment(xml_directory, csv_file_path, song)
            else:
                print("CSV file not found. Please check the path.")
            print()
            # break
        sys.stdout = sys.stdout.stdout  # restore original stdout
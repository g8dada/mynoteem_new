import music21
import os
import copy
from music21 import converter
from tqdm import tqdm

def batch_mxl_to_xml(input_folder, output_folder):
    # os.makedirs(output_folder, exist_ok=True)
    
    for filename in os.listdir(input_folder):
        if filename.endswith(".mxl"):
            mxl_path = os.path.join(input_folder, filename)
            
            # 1. Load the MXL
            try:
                score = converter.parse(mxl_path)
                
                # 2. Define output filename (change extension to .xml)
                output_filename = os.path.splitext(filename)[0] + ".xml"
                output_path = os.path.join(output_folder, output_filename)
                
                # 3. Write as uncompressed XML
                score.write('musicxml', fp=output_path)
                print(f"Converted: {filename} -> {output_filename}")
                
            except Exception as e:
                print(f"Error converting {filename}: {e}")

def slice_xml_by_rests(xml_path, output_dir, min_rest_measures=4):
    print(f"Parsing {xml_path}...")
    s = music21.converter.parse(xml_path)
    
    # FIX 1: Use .parts[0] safely
    part = s.parts[0] 
    
    segments = []
    current_segment = []
    rest_counter = 0
    
    # FIX 2: Better way to get measures
    measures = list(part.getElementsByClass('Measure'))
    
    for m in measures:
        # music21 Measures don't have .flatten(), but they have .notes
        has_notes = len(m.notes) > 0
        
        if has_notes:
            if rest_counter >= min_rest_measures and current_segment:
                segments.append(current_segment)
                current_segment = []
            rest_counter = 0
            current_segment.append(m)
        else:
            rest_counter += 1
            if rest_counter < min_rest_measures:
                current_segment.append(m)

    if current_segment:
        segments.append(current_segment)

    # if not os.path.exists(output_dir):
    #     os.makedirs(output_dir)

    # FIX 3: Correct metadata retrieval
    # .metadata is a property of the Score, no need for getElementsByClass
    original_metadata = s.metadata 
    
    for i, measure_list in enumerate(segments):
        new_score = music21.stream.Score()
        
        # FIX 4: Just assign or insert metadata directly
        if original_metadata:
            new_score.insert(0, copy.deepcopy(original_metadata))
            
        new_part = music21.stream.Part()
        
        for m in measure_list:
            new_part.append(copy.deepcopy(m))
            
        new_score.insert(0, new_part)
        
        out_name = f"verse_{i+1:02d}.xml"
        out_path = os.path.join(output_dir, out_name)
        
        # FIX 5: Ensure the score is well-formed before writing
        new_score.write('musicxml', fp=out_path)
        print(f"Saved: {out_path} (Measures: {len(measure_list)})")


def split_single_mxl(mxl_file_path, output_root_dir, min_rest_measures=8):
    """
    Takes one .mxl file and splits it into segments based on rests.
    """
    # 1. Load the MXL file directly
    print(f"Loading single file: {mxl_file_path}")
    try:
        score = converter.parse(mxl_file_path)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # 2. Create a specific output folder for this file's segments
    base_name = os.path.splitext(os.path.basename(mxl_file_path))[0]
    file_output_dir = os.path.join(output_root_dir, base_name)
    # print(file_output_dir)
    # input()
    if not os.path.exists(file_output_dir):
        # os.makedirs(file_output_dir)
        pass

    # 3. Reuse your existing slicing logic, but passing the 'score' object
    # We need to tweak the logic slightly to accept the score directly
    _process_score_to_segments(score, file_output_dir, min_rest_measures)

def _is_alternating_parts(score):
    """Return True if score has multiple parts that never sing simultaneously."""
    if len(score.parts) <= 1:
        return False
    parts_active = []
    for part in score.parts:
        parts_active.append({m.number: (len(m.notes) > 0) for m in part.getElementsByClass('Measure')})
    all_nums = set().union(*[set(p.keys()) for p in parts_active])
    return all(sum(p.get(n, False) for p in parts_active) <= 1 for n in all_nums)


def _merge_alternating_parts(score):
    """For each measure number, keep the measure from whichever part has notes."""
    by_number = {}
    for part in score.parts:
        for m in part.getElementsByClass('Measure'):
            if m.number not in by_number or len(m.notes) > 0:
                by_number[m.number] = m
    return [by_number[n] for n in sorted(by_number.keys())]


def _process_score_to_segments(score, output_dir, min_rest_measures):
    # This is the logic from your slice_xml_by_rests,
    # but modified to take a score object instead of a path.
    if len(score.parts) > 1 and _is_alternating_parts(score):
        measures = _merge_alternating_parts(score)
    else:
        measures = list(score.parts[0].getElementsByClass('Measure'))

    segments = []
    current_segment = []
    rest_counter = 0
    
    for m in measures:
        has_notes = len(m.notes) > 0
        if has_notes:
            if rest_counter >= min_rest_measures and current_segment:
                segments.append(current_segment)
                current_segment = []
            rest_counter = 0
            current_segment.append(m)
        else:
            rest_counter += 1
            if rest_counter < min_rest_measures:
                current_segment.append(m)

    if current_segment:
        segments.append(current_segment)

    original_metadata = score.metadata 
    
    saved_count = 0
    
    for i, measure_list in enumerate(segments):
        
        has_any_notes = any(len(m.notes) > 0 for m in measure_list)
        if not has_any_notes:
            print(f"Skipping empty segment {i+1}")
            continue
        
        saved_count += 1
        
        new_score = music21.stream.Score()
        if original_metadata:
            new_score.insert(0, copy.deepcopy(original_metadata))
        new_part = music21.stream.Part()
        for m in measure_list:
            new_part.append(copy.deepcopy(m))
        new_score.insert(0, new_part)
        
        out_name = f"verse_{saved_count:02d}.xml"
        # out_path = os.path.join(output_dir, out_name)
        out_path = f"{output_dir}_{out_name}"
        new_score.write('musicxml', fp=out_path)
        print(f"Saved: {out_path}")

####################################################################################################     
# Usage
# min_rest_measures=8 corresponds to roughly 2 lines of silence in your file



# mxl_path = 'mxl_lyrics/'
# xml_path = 'xml_lyrics/'
# batch_mxl_to_xml(mxl_path, xml_path)

# output = 'xml_lyrics_sentence/'
# for xml in os.listdir(xml_path):
#     slice_xml_by_rests(xml_path + xml, output + xml.split('.')[0], min_rest_measures=8)
    
    
    
    
####################################################################################################

# single mxl usage
# target just one specific file
target_dir = '../data/expert_real_mxl'
destination = '../data/expert_real_xml'
os.makedirs(destination, exist_ok=True)

for mxl in tqdm(os.listdir(target_dir), desc="Converting mxl to xml sentence...."):
    # if mxl.startswith('1_'):
    mxl_file = os.path.join(target_dir, mxl)
    
    # if mxl.startswith('6_'):
    #     split_single_mxl(mxl_file, destination, min_rest_measures=3)
    # else:
    #     split_single_mxl(mxl_file, destination, min_rest_measures=4)
    
    split_single_mxl(mxl_file, destination, min_rest_measures=4)
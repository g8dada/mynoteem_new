# check first if you have:
# 1. mxl in `expert_real_mxl`
# 2. xlsx in `expert_real_xlsx`



# Make sure the file names (ignoring extension) in expert_real_mxl and
# expert_real_xlsx line up before doing any inspection. If they don't,
# report the offending names and abort before anything is deleted/regenerated.
echo "Checking whether mxl and xlsx have matching names..."
python check_names_match.py || exit 1

echo "Removing old csv..."
rm -rf ../data/expert_real_csv

echo "Removing old xml..."
rm -rf ../data/expert_real_xml

echo "Creating csv from expert xlsx..."
python xlsx_to_csv.py

echo "Creating xml from expert mxl..."
python xml_sentence.py

echo "\n\nStart Checking Lyrics: \n\n"
python check_xml_csv_align.py
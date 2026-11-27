# check first if you have:
# 1. mxl in `expert_real_mxl`
# 2. xlsx in `expert_real_xlsx`



# Make sure the file names (ignoring extension) in mxl_lyrics_expert and
# expert_real_xlsx line up before doing any inspection. If they don't,
# report the offending names and abort before anything is deleted/regenerated.
MXL_DIR="../data/expert_real_mxl"
XLSX_DIR="../data/expert_real_xlsx"

echo "Checking that file names in $MXL_DIR and $XLSX_DIR match..."

mxl_list=$(mktemp)
xlsx_list=$(mktemp)
ls "$MXL_DIR"/*.mxl 2>/dev/null | sed -e 's#.*/##' -e 's#\.mxl$##' | sort > "$mxl_list"
ls "$XLSX_DIR"/*.xlsx 2>/dev/null | sed -e 's#.*/##' -e 's#\.xlsx$##' | sort > "$xlsx_list"

only_mxl=$(comm -23 "$mxl_list" "$xlsx_list")
only_xlsx=$(comm -13 "$mxl_list" "$xlsx_list")

rm -f "$mxl_list" "$xlsx_list"

if [ -n "$only_mxl" ] || [ -n "$only_xlsx" ]; then
    echo "ERROR: file names in $MXL_DIR and $XLSX_DIR do not match. Aborting."
    if [ -n "$only_mxl" ]; then
        echo "  In $MXL_DIR (.mxl) but missing from $XLSX_DIR (.xlsx):"
        echo "$only_mxl" | sed 's/^/    - /'
    fi
    if [ -n "$only_xlsx" ]; then
        echo "  In $XLSX_DIR (.xlsx) but missing from $MXL_DIR (.mxl):"
        echo "$only_xlsx" | sed 's/^/    - /'
    fi
    exit 1
fi

echo "File names match. Proceeding..."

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
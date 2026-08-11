import os
import sys
from pathlib import Path

# Rewrites a plain sentences-per-line file into M-ABSA's `text#### []` format,
# IN PLACE. Pass the target file explicitly so it can't clobber the wrong one.
if len(sys.argv) != 2:
    raise SystemExit(f"usage: {Path(sys.argv[0]).name} <sentences.txt>")

input_file = Path(sys.argv[1])
output_file = input_file.with_suffix('.new' + input_file.suffix)  # written first, for safety

print(f"Formatting {input_file}...")

with open(input_file, 'r', encoding='utf-8') as infile, \
     open(output_file, 'w', encoding='utf-8') as outfile:
    
    for line in infile:
        line = line.strip()
        if line:
            # Append '#### []' to represent an empty label list
            outfile.write(f"{line}#### []\n")

print(f"Formatting complete. Output saved to {output_file}.")

# Now, rename the formatted file to test.txt
os.replace(output_file, input_file)
print(f"Replaced {input_file} with the formatted content.")
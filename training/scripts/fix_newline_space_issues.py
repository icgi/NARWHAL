import json
from functools import partial
from pathlib import Path
import re
json_path = Path("/REG2025/model/test/decoder_predictions_external.json")


with open(json_path, "r") as f:
    data = json.load(f)

def fix_in_situ(text: str) -> str:
    """Fix 'in situ' occurrences in the text."""
    assert not text.count("in situ") > 1
    if "in situ\n" not in text:
        text = text.replace("in situ", "in situ\n")
    return text

def fix_number_of_spaces_newline(text: str) -> str:
    """Fix number of spaces after newlines."""
    return text.replace("\n   ", "\n  ")

def fix_note(text: str) -> str:
    """Fix 'Note' occurrences in the text."""
    return text.replace("Note", "\n\nNote").replace("\n\n\n", "\n\n")

def fix_n_dot(text: str, n: int) -> str:
    """Fix 'n.' occurrences in the text."""
    if not f"\n {n}." in text:
        text = text.replace(f" {n}.", f"\n  {n}.")
    if f"\n {n}." in text:
        text = text.replace(f"\n {n}.", f"\n  {n}.")
    return text
def fix_newline_dash(text: str) -> str:
    """Fix newline before dash occurrences in the text."""
    return text.replace("\n -", "\n  -")

def fix_single_dash(text: str) -> str:
    """Fix single dash occurrences in the text."""
    #Do this but by looping instead

    out = []
    i = 0
    while True:
        j = text.find(" -", i)
        if j == -1:
            out.append(text[i:])
            break

        # Skip if already formatted:
        # ... "\n -"
        already_newline = (j >= 1 and text[j - 1] == "\n")
        # ... "\n  -"  (newline, then a space, then our " -")
        already_newline_two_spaces = (j >= 2 and text[j - 2] == "\n" and text[j - 1] == " ")

        if already_newline or already_newline_two_spaces:
            out.append(text[i:j + 2])          # keep the existing " -"
        else:
            out.append(text[i:j])               # replace with desired form
            out.append("\n  -")

        i = j + 2

    return "".join(out)

def fix_grade_intermediate(text: str) -> str:
    """Fix 'Grade' occurrences in the text."""
    return text.replace(":Intermediate", ": Intermediate")

def fix_space_at_end(text: str) -> str:
    """Fix space at the end of the text."""
    if text.endswith("Adenocarcinoma"):
        text += " "
    if text.endswith("Squamous cell carcinoma"):
        text += "  "
    return text

def fix_differentiated_space(text: str) -> str:
    if text.startswith("Stomach") and text.endswith("differentiated"):
        text = text.replace("differentiated", "differentiated ")
    return text

fixes = [fix_in_situ, fix_note, partial(fix_n_dot, n=2), partial(fix_n_dot, n=3), partial(fix_n_dot, n=4), fix_grade_intermediate, fix_newline_dash, fix_single_dash, fix_space_at_end, fix_differentiated_space]

#partials don't have name
fixes_per = {fix.__name__ if hasattr(fix, '__name__') else f"partial_{i}": 0 for i, fix in enumerate(fixes)}
num_fixes = 0
fixed_data = []
for elem in data:
    old_report = elem["report"]
    prev_report: str = old_report
    for fix in fixes:
        new_report = fix(prev_report)
        if new_report != prev_report:
            name = fix.__name__ if hasattr(fix, '__name__') else f"partial_{fixes.index(fix)}"
            fixes_per[name] += 1
            print("\n")
            print(f"Fixed report: \n{repr(prev_report)} -> \n{repr(fix_number_of_spaces_newline(new_report))}")
        prev_report = new_report
    new_report = prev_report
    num_fixes += 1 if new_report != old_report else 0
    #Do this last to count properly
    new_report = new_report.strip("\n")
    new_report = fix_number_of_spaces_newline(new_report)
    elem["report"] = new_report
    fixed_data.append(elem)

with open(json_path.parent / "decoder_predictions_external_fixed.json", "w") as f:
    json.dump(fixed_data, f, indent=4)

print(f"Total fixes made: {num_fixes}")
print(f"Percentage of reports fixed: {num_fixes / len(data) * 100:.2f}%")
print("Fixes per type:")
for fix_name, count in fixes_per.items():
    print(f"{fix_name}: {count} times ({count / len(data) * 100:.2f}%)")

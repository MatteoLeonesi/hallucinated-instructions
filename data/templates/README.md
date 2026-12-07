# Public template comparison

`sources.json` gives the eight public documents at the exact revisions cited in the manuscript. `checks.json` records their SHA-256 digests, target sentences found in full and the longest consecutive word overlaps. For MiMo the comparison uses the `chat_template` string from the pinned tokenizer configuration. The comparison searches the published template source, including literal strings. Sources were checked independently during preparation of this supplement.

`python analysis/templates.py` reads the first successful task response with a recorded prompt-token count in each case of the `none` and `rule` conditions. It prints the raw medians and the whole-token values shown in the manuscript. Half-integer medians are rounded to the nearest even integer. The command also displays the recorded public-source checks.

For an independent template-text comparison, save the eight pinned files under the filenames in `sources.json` in a separate directory. Run `python analysis/templates.py --template-dir DIRECTORY`. This checks both the bytes and the comparison results. The supplement contains the inspection results and public revision links. Each provider's private runtime template could differ from its public template.

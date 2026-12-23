# Elizabethan and Jacobean plays

Plays by other playwrights, to test whether more text of the same kind helps
a model whose target is Shakespeare (#9). Shakespeare's own files stay in
`data/shakespeare/`, and its validation file remains the measure of the target.

`python -m folio.data` reads the editions below, cleans them and writes
`train.txt` (6,038,313 characters) and `val.txt` (225,992). `val.txt` holds
two plays no run trains on (one Marlowe, one Webster), so it scores how far a
model's voice has moved away from Shakespeare's, and is not a Shakespeare score.

## Sources

All are Project Gutenberg editions (https://www.gutenberg.org/ebooks/NUMBER),
of public domain texts; Project Gutenberg's licence terms (in each file) apply to
the e-text. Each file's SHA-256 is pinned in `folio.data`. Characters are those
the cleaner keeps.

| Ebook | Author | Title | Characters | Use |
|---|---|---|---|---|
| 811 | Christopher Marlowe | The Tragical History of Doctor Faustus | 81,191 | train |
| 901 | Christopher Marlowe | The Jew of Malta | 95,800 | validation |
| 1094 | Christopher Marlowe | Tamburlaine the Great, Part 1 | 93,641 | train |
| 1589 | Christopher Marlowe | Tamburlaine the Great, Part 2 | 91,748 | train |
| 2232 | John Webster | The Duchess of Malfi | 130,193 | validation |
| 6043 | Thomas Kyd | The Spanish Tragedie | 98,145 | train |
| 12039 | John Fletcher | Beaumont and Fletcher's Works, Vol. 01 of 10: the Custom o | 122,640 | train |
| 12040 | John Fletcher | Beaumont and Fletcher's Works, Vol. 02 of 10: the Humourou | 120,435 | train |
| 12098 | John Fletcher | The Elder Brother | 200,891 | train |
| 12221 | John Fletcher | Beggars Bush: A Comedy | 96,759 | train |
| 12222 | John Fletcher | The Faithful Shepherdess | 98,227 | train |
| 13425 | John Fletcher | Wit Without Money; A Comedy | 104,541 | train |
| 14548 | Francis Beaumont | The Laws of Candy | 91,697 | train |
| 14549 | John Fletcher | Rule a Wife, and Have a Wife | 99,647 | train |
| 20288 | Christopher Marlowe | Edward the Second | 110,248 | train |
| 20890 | George Chapman | Bussy D'Ambois and The Revenge of Bussy D'Ambois | 233,216 | train |
| 35000 | Francis Beaumont | The Mad Lover, a Tragi-Comedy | 94,652 | train |
| 35303 | Francis Beaumont | Beaumont and Fletcher's Works, Vol. 08 of 10 | 537,667 | train |
| 39249 | Francis Beaumont | Beaumont and Fletcher's Works, Vol. 03 of 10: The Loyal Su | 132,727 | train |
| 45780 | Francis Beaumont | Beaumont and Fletcher's Works, Vol. 05 of 10 | 540,613 | train |
| 45781 | Francis Beaumont | Beaumont and Fletcher's Works, Vol. 06 of 10 | 548,971 | train |
| 47156 | Francis Beaumont | Beaumont and Fletcher's Works, Vol. 07 of 10 | 540,133 | train |
| 47240 | Francis Beaumont | Beaumont and Fletcher's Works, Vol. 09 of 10 | 527,639 | train |
| 50031 | Francis Beaumont | Beaumont and Fletcher's Works, Vol. 04 of 10 | 532,236 | train |
| 50096 | Francis Beaumont | Beaumont and Fletcher's Works, Vol. 10 of 10 | 482,727 | train |
| 55625 | John Webster | Webster & Tourneur | 457,934 | train |

Some Beaumont and Fletcher plays are in two ebooks (a volume and the play on
its own); a speech already taken from an earlier edition is skipped. Volumes 1
to 3 of Beaumont and Fletcher come as single-play ebooks, and not every play of
those volumes is among the ones listed. The Marlowe works volume 3 (ebook
21262) is nearly all notes and is not used. Doctor Faustus is the longer text
only (ebook 811).

## Cleaning

The output is the Shakespeare format: `SPEAKER:` then the lines, speeches
separated by a blank line, with typographic characters reduced to plain ones.

1. A speech opens with `NAME. text`, an italic `_Name._ text`, or a `Name:`
   line. Speaker tags seen fewer than three times in an edition are dropped,
   as headings and notes look like speakers once.
2. Stage directions, footnote marks, editors' brackets and braces, line
   numbers, introductions, notes and cast lists are removed. The Shakespeare
   cleaner also drops stage directions; keeping them is a later experiment.
3. Abbreviated speaker names are expanded from the names that stage directions
   and italicised mentions bring in the same edition (`Theo.` to `THEODORET`). Names
   never spelled out stay abbreviated (about a quarter of speeches use a tag
   of four letters or fewer), where Shakespeare's file uses full names.
4. The Spanish Tragedy is in early spelling. Its u/v and i/j are changed to
   the spelling Shakespeare's file uses (`liue` to `live`) when the original is
   not a word there and a flipped spelling is.
5. Characters outside Shakespeare's alphabet are removed, so the vocabulary is
   unchanged and models trained on either corpus share one tokenizer.

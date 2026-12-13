import json

import pytest

from psc.speech import align
from psc.speech.align import expected_sounds, read_words
from psc.speech.labels import family, word_phones


@pytest.mark.parametrize(
    "word, position, heard, expected",
    [
        ("K AE1 T", 2, "<DEL>", "final_stop"),  # Table 1: cat -> ca
        ("K AE1 T", 2, "T*", "final_stop"),
        ("K AE1 T", 2, "S", "other"),
        ("T AY1 M", 0, "D", "aspiration"),  # time -> dime
        ("S T AA1 P", 1, "D", "other"),  # stops after s are never aspirated
        ("P L EY1", 1, "<DEL>", "cluster"),  # play -> pay
        ("L EY1", 0, "<DEL>", "other"),
        ("SH IH1 P", 1, "IY", "vowel_quality"),  # ship -> sheep
        ("SH IH1 P", 1, "<unk>", "other"),
        ("TH IH1 NG K", 0, "T", "interdental"),  # think -> tink
        ("TH R IY1", 0, "S", "interdental"),
        ("TH IH1 NG K", 0, "<DEL>", "other"),
    ],
)
def test_family_rules_follow_table_1(word, position, heard, expected):
    assert family(word_phones(0, "", word.split())[position], heard) == expected


def test_sounds_are_grouped_into_words(tmp_path):
    words = [(0, 0.3, "go"), (0.3, 0.6, "in"), (0.6, 0.9, "")]
    sounds = [(0, 0.1, "G"), (0.1, 0.3, "OW1"), (0.3, 0.5, "IH0"), (0.5, 0.6, "N"), (0.6, 0.9, "sil")]
    table = tmp_path / "a.csv"
    table.write_text(
        "Begin,End,Label,Type,Speaker\n"
        + "".join(f"{s},{e},{w},words,x\n" for s, e, w in words)
        + "".join(f"{s},{e},{p},phones,x\n" for s, e, p in sounds)
    )
    tree = tmp_path / "a.json"
    tree.write_text(
        json.dumps({"tiers": {"words": {"entries": words}, "phones": {"entries": sounds}}})
    )
    for path in (table, tree):
        assert [(w, [s[2] for s in grouped]) for w, grouped in read_words(path)] == [
            ("go", ["G", "OW"]),
            ("in", ["IH", "N"]),
        ]


def test_expected_sounds_ignore_reduced_forms(tmp_path):
    path = tmp_path / "d.dict"
    path.write_text("that\t0.06\t0.1\t1\t1\tDH AH0\nthat\t0.99\t0.1\t1\t1\tDH AE1 T\nis\tIH1 Z\n")
    assert expected_sounds(["that", "is"], path) == {"that": "DH AE1 T", "is": "IH1 Z"}
    with pytest.raises(ValueError, match="xyz"):
        expected_sounds(["xyz"], path)


def test_each_sentence_gets_its_own_dictionary_name(tmp_path, monkeypatch):
    """MFA reuses a compiled dictionary with the same file name, whatever it contains."""
    names = []

    def mfa(command, **_):
        names.append(command[4])
        (tmp_path / "a.json").write_text("{}")
        return align.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(align.subprocess, "run", mfa)
    monkeypatch.setattr(align, "expected_sounds", lambda words: dict.fromkeys(words, "AH0"))
    for words in (["a"], ["b"], ["b", "a"], ["a", "b"]):
        align.align_one(tmp_path / "x.wav", words, tmp_path)
    assert len(set(names)) == 3 and names[2] == names[3]

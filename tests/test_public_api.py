import jiwer


def test_package_exports():
    names = jiwer.__all__
    assert names
    assert all(isinstance(name, str) for name in names)
    assert len(set(names)) == len(names)
    assert {
        "visualize_alignment",
        "wer",
        "cer",
        "process_words",
        "WordOutput",
        "Compose",
        "wer_default",
    } <= set(names)

    namespace = {}
    exec("from jiwer import *", namespace)

    exported = set(namespace) - {"__builtins__"}
    assert exported == set(names)
    for name in names:
        assert namespace[name] is getattr(jiwer, name)
    assert namespace["wer"]("hello world", "hello world") == 0.0

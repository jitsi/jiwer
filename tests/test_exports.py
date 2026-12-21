import jiwer


def test_public_exports():
    namespace = {}
    exec("from jiwer import *", namespace)

    assert namespace["wer"] is jiwer.wer
    assert namespace["WordOutput"] is jiwer.WordOutput
    assert namespace["Compose"] is jiwer.Compose
    assert namespace["wer_default"] is jiwer.wer_default
    assert namespace["visualize_alignment"] is jiwer.visualize_alignment

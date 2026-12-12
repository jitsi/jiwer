from jiwer import RemovePunctuation, wer


def perform_computation(num_sentences):
    truth = ["this is a speed test" for _ in range(0, num_sentences)]
    hypo = ["this is not a speed test" for _ in range(0, num_sentences)]

    wer(truth, hypo)


def test_speed_n1(benchmark):
    benchmark(perform_computation, 1)


def test_speed_n10(benchmark):
    benchmark(perform_computation, 10)


def test_speed_n100(benchmark):
    benchmark(perform_computation, 100)


def test_speed_n1000(benchmark):
    benchmark(perform_computation, 1000)


def test_remove_punctuation(benchmark):
    sentences = ["Hello, world!", "你好，世界！", "Price: $5."] * 100
    transform = RemovePunctuation()
    result = benchmark(transform, sentences)
    assert result == ["Hello world", "你好世界", "Price $5"] * 100

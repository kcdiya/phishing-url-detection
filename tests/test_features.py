import numpy as np

from src.data.preprocess import canonicalize_url
from src.data.tokenizer import CharTokenizer
from src.features.lexical_features import extract_features, shannon_entropy


def test_shannon_entropy_uniform_vs_repeated():
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("abcd") > shannon_entropy("aaab")


def test_extract_features_https_flag():
    f = extract_features("https://example.com/login")
    assert f["has_https"] == 1
    f2 = extract_features("http://example.com/login")
    assert f2["has_https"] == 0


def test_extract_features_ip_detection():
    f = extract_features("http://192.168.1.1/login.php")
    assert f["has_ip_address"] == 1


def test_extract_features_suspicious_words():
    f = extract_features("http://secure-login-verify.tk/account")
    assert f["num_suspicious_words"] >= 2


def test_canonicalize_adds_scheme():
    assert canonicalize_url("example.com/path").startswith("http://")


def test_canonicalize_lowercases_host():
    out = canonicalize_url("HTTPS://ExamplE.COM/Path")
    assert out.startswith("https://example.com")
    assert "/Path" in out  # path case preserved


def test_tokenizer_padding_and_truncation():
    vocab = {"<PAD>": 0, "<UNK>": 1, "a": 2, "b": 3}
    tok = CharTokenizer(vocab, max_len=5)
    encoded = tok.encode("ab")
    assert len(encoded) == 5
    assert encoded[:2] == [2, 3]
    assert encoded[2:] == [0, 0, 0]

    encoded_long = tok.encode("abababab")
    assert len(encoded_long) == 5


def test_tokenizer_unknown_char_maps_to_unk():
    vocab = {"<PAD>": 0, "<UNK>": 1, "a": 2}
    tok = CharTokenizer(vocab, max_len=3)
    encoded = tok.encode("az")
    assert encoded[0] == 2
    assert encoded[1] == 1  # 'z' unseen -> UNK


def test_tokenizer_transform_shape():
    vocab = {"<PAD>": 0, "<UNK>": 1, "a": 2, "b": 3}
    tok = CharTokenizer(vocab, max_len=4)
    arr = tok.transform(["ab", "ba", "aaaa"])
    assert arr.shape == (3, 4)
    assert isinstance(arr, np.ndarray)

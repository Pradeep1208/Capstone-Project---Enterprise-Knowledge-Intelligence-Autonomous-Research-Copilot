from src.evaluation import ndcg_at_k, numeric_match, precision_at_k, recall_at_k, reciprocal_rank, token_f1


def test_ranking_metrics():
    ranked, rel = ["a", "b", "c", "d"], {"b", "d"}
    assert recall_at_k(ranked, rel, 2) == 0.5
    assert precision_at_k(ranked, rel, 4) == 0.5
    assert reciprocal_rank(ranked, rel) == 0.5
    assert 0 < ndcg_at_k(ranked, rel, 4) < 1
    assert ndcg_at_k(["b", "d"], rel, 2) == 1.0


def test_answer_metrics():
    assert numeric_match("Capex was $1,577 million", "$1577.00")
    assert numeric_match("about 1,600", "$1577.00") is False
    assert numeric_match("yes", "no numbers") is None
    assert token_f1("the cat sat", "the cat sat") == 1.0

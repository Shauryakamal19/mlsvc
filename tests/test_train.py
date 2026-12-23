def test_quality_gate(trained):
    assert trained["test_roc_auc"] > 0.95
    assert trained["test_accuracy"] > 0.92
    assert len(trained["features"]) == 30

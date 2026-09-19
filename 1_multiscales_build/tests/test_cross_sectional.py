import pandas as pd


def test_cross_sectional_logic():
    df = pd.DataFrame({"Subject": ["a", "a", "b"], "Session": ["M000", "M018", "M000"]})
    base = df[df["Session"] == "M000"]
    assert len(base) == 2
    assert not base["Subject"].duplicated().any()

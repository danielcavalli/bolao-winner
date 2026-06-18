"""RFC section 7: settled matches must be excluded from the optimization slate.

Pins the real regression: Iran 2-2 New Zealand (settled, Portuguese 'Irã/Nova
Zelândia' in the CSV vs English 'Iran/New Zealand' in MATCHES) must NOT appear
as a live pick, while the four upcoming June-16 fixtures remain.
"""
from wcbolao.data.slate import canon, upcoming_slate


def test_canon_is_bilingual():
    assert canon("Irã") == canon("Iran")
    assert canon("Nova Zelândia") == canon("New Zealand")
    assert canon("França") == canon("France")


def test_settled_iran_nz_excluded_others_kept():
    upcoming, settled = upcoming_slate("data/slates/2026-06-16.yaml")
    up_keys = {e["key"] for e in upcoming}
    settled_keys = {e["key"] for e in settled}

    assert "Iran vs New Zealand" in settled_keys
    assert "Iran vs New Zealand" not in up_keys
    # it is recognised as the real 2-2 draw
    s = next(e for e in settled if e["key"] == "Iran vs New Zealand")
    assert s["actual"] == (2, 2)

    # the four genuinely upcoming June-16 fixtures survive
    for k in ("France vs Senegal", "Iraq vs Norway", "Argentina vs Algeria", "Austria vs Jordan"):
        assert k in up_keys

from app.citations import check_citations

ALLOWED = {"[a b.pdf, p.1]", "[a b.pdf, p.7]", "[c.pdf, p.2]"}


def test_spacing_and_groups_are_accepted():
    text = "x [a b.pdf, p. 1] y [a b.pdf, p.1, 7; c.pdf, p.2]"
    assert check_citations(text, ALLOWED) == (
        "x [a b.pdf, p.1] y [a b.pdf, p.1][a b.pdf, p.7][c.pdf, p.2]"
    )


def test_unseen_pages_are_removed():
    assert check_citations("x [a b.pdf, p.7-8] [c.pdf, p.9]", ALLOWED) == "x [a b.pdf, p.7] "

from scripts.check_release import ROOT, inspect_figure, inspect_text, public_paper_file


def test_private_path_and_token_are_detected():
    assert inspect_text('x = "' + '/ho' + 'me/private/data"')
    assert inspect_text('ghp_' + 'a' * 36)
    assert not inspect_text('https://github.com/DingdongD/CurveExit_AAAI27')


def test_paper_release_excludes_sources():
    for name in ('README.md', 'appendix.pdf', 'figures/example.png'):
        assert public_paper_file('paper/' + name)
    for name in ('latex/images/example.pdf', 'main.tex', 'ref.bib', 'figures/example.tex'):
        assert not public_paper_file('paper/' + name)


def test_figure_scan_rejects_invalid_or_annotated_png():
    png = (ROOT / 'paper/figures/s3dis-speedups.png').read_bytes()
    assert not inspect_figure(png)
    assert inspect_figure(b'not a PNG')
    assert inspect_figure(png[:-12])
    assert inspect_figure(png.replace(b'pHYs', b'tEXt', 1))

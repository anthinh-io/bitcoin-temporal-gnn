from check_report import check_report, main


def write(tmp_path, text):
    report = tmp_path / "report.md"
    report.write_text(text, encoding="utf-8")
    return report


def test_footnote_reference_without_definition_is_reported(tmp_path):
    report = write(tmp_path, "AddGraph[^addgraph] dùng GCN.\n")

    assert check_report(report) == ["footnote [^addgraph] is referenced but not defined"]


def test_footnote_definition_without_reference_is_reported(tmp_path):
    report = write(
        tmp_path,
        "AddGraph[^addgraph] dùng GCN.\n\n"
        "[^addgraph]: Zheng et al. IJCAI 2019.\n"
        "[^netwalk]: Yu et al. KDD 2018.\n",
    )

    assert check_report(report) == ["footnote [^netwalk] is defined but never referenced"]


def test_image_path_to_missing_file_is_reported_relative_to_the_report(tmp_path):
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "degree.png").write_bytes(b"png")
    report = write(
        tmp_path,
        "![Bậc node](figures/degree.png)\n\n"
        "![Kiến trúc](figures/architecture.svg)\n\n"
        '<img src="figures/ratings.png" alt="Rating">\n\n'
        "![SNAP](https://snap.stanford.edu/logo.png)\n",
    )

    assert check_report(report) == [
        "image figures/architecture.svg does not exist",
        "image figures/ratings.png does not exist",
    ]


def test_command_line_exits_zero_for_a_passing_report(tmp_path, capsys):
    report = write(tmp_path, "AddGraph[^addgraph].\n\n[^addgraph]: Zheng et al. IJCAI 2019.\n")

    assert main([str(report)]) == 0
    assert capsys.readouterr().out == f"{report}: OK\n"


def test_command_line_exits_one_and_lists_problems_for_a_failing_report(tmp_path, capsys):
    report = write(tmp_path, "AddGraph[^addgraph].\n\n![Hình](figures/missing.png)\n")

    assert main([str(report)]) == 1
    assert capsys.readouterr().out == (
        f"{report}: footnote [^addgraph] is referenced but not defined\n"
        f"{report}: image figures/missing.png does not exist\n"
    )


def test_command_line_without_a_report_exits_two_and_prints_usage(capsys):
    assert main([]) == 2
    assert capsys.readouterr().err == "usage: check_report.py REPORT.md [REPORT.md ...]\n"

import pytest

from asm1_influent_generator import COLUMN_NAMES
from asm1_influent_generator.skeleton import app


def test_main(capsys, tmp_path, monkeypatch):
    """Test the main function"""
    # capsys is a pytest fixture that allows asserts against stdout/stderr
    # https://docs.pytest.org/en/stable/capture.html
    monkeypatch.chdir(tmp_path)  # the command writes CSV files to the working directory
    with pytest.raises(SystemExit):
        app(['10'])
    captured = capsys.readouterr()
    assert 'I created 10 samples for you! I saved them into your working directory.' in captured.out


def test_csv_header(tmp_path, monkeypatch):
    """The first line of the CSV file names all columns"""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        app(['1'])
    with open(tmp_path / 'generated_samples1.csv', encoding='utf-8') as f:
        header = f.readline().strip()
        first_row = f.readline().split(',')
    assert header == '# ' + ','.join(COLUMN_NAMES)
    assert len(first_row) == len(COLUMN_NAMES)

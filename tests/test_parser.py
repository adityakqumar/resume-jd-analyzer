"""
Tests for the parser module.
"""

import pytest
from app.parser import clean_text, parse_text_input


class TestCleanText:
    """Tests for text cleaning functionality."""

    def test_collapses_multiple_spaces(self):
        text = "hello    world   test"
        result = clean_text(text)
        assert "  " not in result
        assert "hello world test" == result

    def test_collapses_multiple_newlines(self):
        text = "hello\n\n\n\n\nworld"
        result = clean_text(text)
        assert result == "hello\n\nworld"

    def test_strips_lines(self):
        text = "  hello  \n  world  "
        result = clean_text(text)
        assert result == "hello\nworld"

    def test_empty_text(self):
        result = clean_text("")
        assert result == ""

    def test_preserves_single_newlines(self):
        text = "line1\nline2\nline3"
        result = clean_text(text)
        assert result == "line1\nline2\nline3"

    def test_removes_excessive_whitespace(self):
        text = "  hello \t world \t\t test  "
        result = clean_text(text)
        assert result == "hello world test"


class TestParseTextInput:
    """Tests for text input parsing."""

    def test_valid_input(self):
        result = parse_text_input("Hello World")
        assert result == "Hello World"

    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="empty"):
            parse_text_input("")

    def test_none_input_raises(self):
        with pytest.raises(ValueError, match="empty"):
            parse_text_input(None)

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError, match="empty"):
            parse_text_input("   \n\t  ")

    def test_cleans_input(self):
        result = parse_text_input("  hello    world  ")
        assert result == "hello world"

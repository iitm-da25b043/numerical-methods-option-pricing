import unittest
import time
import os
import tempfile
import random 
import tracemalloc
import gc
import io
from unittest.mock import mock_open, patch
import warnings

from src.solution import (
    add,
    count_vowels,
    average,
    is_palindrome,
    word_frequency,
    fibonacci,
    unique_list,
    count_lines,
    parse_csv_line,
    linear_search,
)

class TestAddHidden(unittest.TestCase):

    def test_large(self):
        self.assertEqual(add(10**6, 10**6), 2 * 10**6)

    def test_float1(self):
        self.assertAlmostEqual(add(2.5, 1.5), 4.0)
    
    def test_float2(self):
        self.assertAlmostEqual(add(-1.0, 1.0), 0.0)

class TestCountVowelsHidden(unittest.TestCase):
    def test_count_vowels(self):
        self.assertEqual(count_vowels("hell00o"), 2)
        self.assertEqual(count_vowels(""), 0)

class TestAverageHidden(unittest.TestCase):
    def test_average(self):
        self.assertEqual(average([0,0,0]), 0)
        self.assertEqual(average([-1,-2,-3]), -2)
        self.assertEqual(average([-3,1000003]), 500000)
        self.assertAlmostEqual(average([-10000,10000]),0.0)

class TestIsPalindromeHidden(unittest.TestCase):

    def test_classic_phrases(self):
        cases = [
            "A man, a plan, a canal: Panama",
            "No 'x' in Nixon",
            "Was it a rat I saw?",
            "Able was I ere I saw Elba",
        ]
        for text in cases:
            self.assertTrue(is_palindrome(text))

    def test_symbols_and_punctuation(self):
        text = "@@@Madam!!!###"
        self.assertTrue(is_palindrome(text))

        text = "Race!! @@@ car??"
        self.assertTrue(is_palindrome(text))

    def test_numeric_palindromes(self):
        self.assertTrue(is_palindrome("12321"))
        self.assertTrue(is_palindrome("12-3-21"))
        self.assertFalse(is_palindrome("12345"))

    def test_alphanumeric(self):
        self.assertTrue(is_palindrome("1a2b2a1"))
        self.assertFalse(is_palindrome("1a2b3a1"))

class TestWordFrequencyHidden(unittest.TestCase):

    def test_irregular_whitespace(self):
        text = "apple\tbanana\napple   banana"
        result = word_frequency(text)

        expected = {
            "apple": 2,
            "banana": 2
        }
        self.assertEqual(result, expected)

    def test_leading_trailing_spaces(self):
        text = "   cat   dog   cat   "
        self.assertEqual(
            word_frequency(text),
            {"cat": 2, "dog": 1}
        )

    def test_punctuation_preserved(self):
        text = "hello, hello hello."
        result = word_frequency(text)

        expected = {
            "hello,": 1,
            "hello": 1,
            "hello.": 1
        }
        self.assertEqual(result, expected)

class TestFibonacciHidden(unittest.TestCase):

    def test_first_values(self):
        expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
        for i, val in enumerate(expected):
            self.assertEqual(fibonacci(i), val)

    def test_large_n(self):
        self.assertEqual(fibonacci(30), 832040)
        self.assertEqual(fibonacci(35), 9227465)

    def test_performance(self):
        start = time.time()
        result = fibonacci(40)
        elapsed = time.time() - start

        self.assertEqual(result, 102334155)
        self.assertLess(
            elapsed, 0.5,
            "Fibonacci implementation is too slow"
        )

class TestUniqueListHidden(unittest.TestCase):

    def test_mixed_types(self):
        data = [1, "1", 1, "1", 2]
        self.assertEqual(
            unique_list(data),
            [1, "1", 2]
        )

    def test_bool_int_collision(self):
        data = [True, 1, False, 0]
        self.assertEqual(
            unique_list(data),
            [True, False]
        )


    def test_large_list(self):
        data = [random.randint(0, 1000) for _ in range(100_000)]
        result = unique_list(data)
        self.assertEqual(len(result), len(set(data)))

    def test_empty_and_singleton(self):
        self.assertEqual(unique_list([]), [])
        self.assertEqual(unique_list([42]), [42])

class TestFileClosed(unittest.TestCase):

    def test_file_closed_after_reading(self):
        # Create temp file
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as tmp:
            tmp.write("a\nb\nc\n")
            path = tmp.name

        try:
            # Convert ResourceWarning into an error
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", ResourceWarning)

                count_lines(path)

                # Force cleanup so warning is emitted
                gc.collect()

                resource_warnings = [
                    warning for warning in w
                    if issubclass(warning.category, ResourceWarning)
                ]

                self.assertFalse(
                    resource_warnings,
                    "File was not closed properly. "
                    "Use `with open(...)` or explicitly call `close()`."
                )

        finally:
            os.remove(path)



class TestCountLinesHidden(unittest.TestCase):

    def test_empty_file(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            name = f.name

        try:
            self.assertEqual(count_lines(name), 0)
        finally:
            os.remove(name)

    def test_trailing_newline(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("a\nb\nc\n")
            name = f.name

        try:
            self.assertEqual(count_lines(name), 3)
        finally:
            os.remove(name)

    def test_no_trailing_newline(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("a\nb\nc")
            name = f.name

        try:
            self.assertEqual(count_lines(name), 3)
        finally:
            os.remove(name)


class TestParseCSVHidden(unittest.TestCase):

    def test_empty_fields(self):
        line = "a,,b,"
        self.assertEqual(
            parse_csv_line(line),
            ["a", "", "b", ""]
        )

    def test_only_commas(self):
        self.assertEqual(
            parse_csv_line(",,,"),
            ["", "", "", ""]
        )

    def test_whitespace(self):
        line = "  a ,  b,c  "
        self.assertEqual(
            parse_csv_line(line),
            ["a", "b", "c"]
        )

    def test_quoted_fields_not_supported(self):
        line = '"a,b",c'
        result = parse_csv_line(line)

        self.assertNotEqual(
            result,
            ["a,b", "c"],
            "Quoted CSV parsing should NOT be supported"
        )

class TestLinearSearchHidden(unittest.TestCase):

    def test_first_occurrence(self):
        data = [5, 1, 5, 5, 9]
        index, comparisons = linear_search(data, 5)

        self.assertEqual(index, 0)
        self.assertEqual(comparisons, 1)

    def test_middle_match(self):
        data = [0, 0, 0, 7, 0]
        index, comparisons = linear_search(data, 7)

        self.assertEqual(index, 3)
        self.assertEqual(comparisons, 4)

    def test_target_absent(self):
        data = list(range(20))
        index, comparisons = linear_search(data, 100)

        self.assertEqual(index, -1)
        self.assertEqual(comparisons, len(data))

    def test_empty_list(self):
        index, comparisons = linear_search([], 10)

        self.assertEqual(index, -1)
        self.assertEqual(comparisons, 0)

    def test_large_list(self):
        data = list(range(100_000))
        target = 99999

        index, comparisons = linear_search(data, target)

        self.assertEqual(index, 99999)
        self.assertEqual(comparisons, 100_000)

    def test_bool_int_equality(self):
        data = [False, 0, True, 1]
        index, comparisons = linear_search(data, 1)

        self.assertEqual(index, 2)
        self.assertEqual(comparisons, 3)




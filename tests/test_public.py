import os
import tempfile
import unittest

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
    euclidean_distance,
)


class TestAdd(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)
        self.assertEqual(add(-1, 1), 0)


class TestCountVowels(unittest.TestCase):
    def test_count_vowels(self):
        self.assertEqual(count_vowels("hello"), 2)
        self.assertEqual(count_vowels("xyz"), 0)


class TestAverage(unittest.TestCase):
    def test_average(self):
        self.assertEqual(average([1, 2, 3]), 2)


class TestPalindrome(unittest.TestCase):
    def test_palindrom(self):
        self.assertTrue(is_palindrome("Madam"))
        self.assertFalse(is_palindrome("Hello"))


class TestWordFrequency(unittest.TestCase):
    def test_basic_sentence(self):
        text = "apple banana apple"
        expected = {"apple": 2, "banana": 1}
        self.assertEqual(word_frequency(text), expected)

    def test_single_word(self):
        self.assertEqual(word_frequency("hello"), {"hello": 1})

    def test_case_insensitive(self):
        text = "Dog dog DOG"
        expected = {"dog": 3}
        self.assertEqual(word_frequency(text), expected)


class TestFibonacci(unittest.TestCase):

    def test_base_cases(self):
        self.assertEqual(fibonacci(0), 0)
        self.assertEqual(fibonacci(1), 1)

    def test_small_numbers(self):
        self.assertEqual(fibonacci(2), 1)
        self.assertEqual(fibonacci(3), 2)
        self.assertEqual(fibonacci(5), 5)

    def test_medium_number(self):
        self.assertEqual(fibonacci(10), 55)


class TestUniqueList(unittest.TestCase):

    def test_basic_duplicates(self):
        data = [24, 1, 2, 2, 3, 1]
        self.assertEqual(unique_list(data), [24, 1, 2, 3])

    def test_no_duplicates(self):
        data = ["a", "b", "c"]
        self.assertEqual(unique_list(data), data)

    def test_string_list(self):
        data = ["apple", "banana", "apple", "cherry"]
        self.assertEqual(unique_list(data), ["apple", "banana", "cherry"])


class TestCountLines(unittest.TestCase):

    def test_multiple_lines(self):
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as f:
            f.write("Line one\nLine two\nLine three\n")
            temp_name = f.name

        try:
            self.assertEqual(count_lines(temp_name), 3)
        finally:
            os.remove(temp_name)

    def test_single_line(self):
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as f:
            f.write("Only one line")
            temp_name = f.name

        try:
            self.assertEqual(count_lines(temp_name), 1)
        finally:
            os.remove(temp_name)


class TestParseCSV(unittest.TestCase):

    def test_simple_csv(self):
        line = "a,b,c"
        self.assertEqual(parse_csv_line(line), ["a", "b", "c"])

    def test_spaces(self):
        line = "apple, banana, cherry"
        self.assertEqual(parse_csv_line(line), ["apple", "banana", "cherry"])

    def test_numeric_values(self):
        line = "1,2,3"
        self.assertEqual(parse_csv_line(line), ["1", "2", "3"])


class TestLinearSearch(unittest.TestCase):

    def test_target_present(self):
        data = [4, 2, 7, 1]
        index, comparisons = linear_search(data, 7)
        self.assertEqual(index, 2)
        self.assertEqual(comparisons, 3)

    def test_target_at_start(self):
        data = [5, 3, 1]
        index, comparisons = linear_search(data, 5)
        self.assertEqual(index, 0)
        self.assertEqual(comparisons, 1)

    def test_target_absent(self):
        data = [1, 2, 3]
        index, comparisons = linear_search(data, 4)
        self.assertEqual(index, -1)
        self.assertEqual(comparisons, 3)

class TestEuclideanDistance(unittest.TestCase):

    def test_distance_zero(self):
        self.assertEqual(euclidean_distance([0, 0], [0, 0]), 0.0)

    def test_distance(self):
        self.assertAlmostEqual(euclidean_distance([0, 0], [3, 4]), 5.0)

    def test_distance_symmetric(self):
        a = [1, 2, 3]
        b = [4, 5, 6]
        self.assertEqual(
            euclidean_distance(a, b),
            euclidean_distance(b, a)
        )

if __name__ == "__main__":
    unittest.main()

import itertools
import unittest

import nltk
from nltk.grammar import CFG
from nltk.parse import ChartParser


def _accepted_sentences(grammar, words, max_length):
    parser = ChartParser(grammar)
    accepted = set()
    for length in range(1, max_length + 1):
        for sentence in itertools.product(words, repeat=length):
            if next(parser.parse(list(sentence)), None) is not None:
                accepted.add(sentence)
    return accepted


class ChomskyNormalFormForCFGTest(unittest.TestCase):
    def test_simple(self):
        grammar = CFG.fromstring(
            """
          S -> NP VP
          PP -> P NP
          NP -> Det N | NP PP P
          VP -> V NP | VP PP
          VP -> Det
          Det -> 'a' | 'the'
          N -> 'dog' | 'cat'
          V -> 'chased' | 'sat'
          P -> 'on' | 'in'
        """
        )
        self.assertFalse(grammar.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar.is_chomsky_normal_form())
        grammar = grammar.chomsky_normal_form(flexible=True)
        self.assertTrue(grammar.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar.is_chomsky_normal_form())

        grammar2 = CFG.fromstring(
            """
          S -> NP VP
          NP -> VP N P
          VP -> P
          N -> 'dog' | 'cat'
          P -> 'on' | 'in'
        """
        )
        self.assertFalse(grammar2.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar2.is_chomsky_normal_form())
        grammar2 = grammar2.chomsky_normal_form()
        self.assertTrue(grammar2.is_flexible_chomsky_normal_form())
        self.assertTrue(grammar2.is_chomsky_normal_form())

    def test_complex(self):
        grammar = nltk.data.load("grammars/large_grammars/atis.cfg")
        self.assertFalse(grammar.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar.is_chomsky_normal_form())
        grammar = grammar.chomsky_normal_form(flexible=True)
        self.assertTrue(grammar.is_flexible_chomsky_normal_form())
        self.assertFalse(grammar.is_chomsky_normal_form())

    def test_mixed_rules_keep_terminals_distinct(self):
        grammar = CFG.fromstring(
            """
          S -> Q A | D A
          Q -> N "?"
          D -> N "."
          N -> "n"
          A -> "yes" "!"
        """
        )
        cnf = grammar.chomsky_normal_form()
        self.assertTrue(cnf.is_chomsky_normal_form())
        words = ["n", "?", ".", "yes", "!"]
        self.assertEqual(
            _accepted_sentences(grammar, words, 4),
            _accepted_sentences(cnf, words, 4),
        )

    def test_terminal_before_last_two_symbols(self):
        grammar = CFG.fromstring(
            """
          S -> "a" B "c"
          B -> "b"
        """
        )
        cnf = grammar.chomsky_normal_form()
        self.assertTrue(cnf.is_chomsky_normal_form())
        words = ["a", "b", "c"]
        self.assertEqual(
            _accepted_sentences(grammar, words, 3),
            _accepted_sentences(cnf, words, 3),
        )

    def test_mixed_rule_name_does_not_clash_with_binarised_rule(self):
        grammar = CFG.fromstring(
            """
          S -> X
          X -> X X Z | Y "x"
          Y -> "y"
          Z -> "z"
        """
        )
        cnf = grammar.chomsky_normal_form()
        self.assertTrue(cnf.is_chomsky_normal_form())
        words = ["x", "y", "z"]
        self.assertEqual(
            _accepted_sentences(grammar, words, 4),
            _accepted_sentences(cnf, words, 4),
        )

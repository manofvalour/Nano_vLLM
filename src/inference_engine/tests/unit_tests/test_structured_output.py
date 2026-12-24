import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from inference_engine.structured_output import (
    GrammarCache,
    TokenSequenceGrammar,
    compile_grammar,
)


def test_compile_grammar_builds_one_mask_per_step():
    grammar = compile_grammar("1,2|3|4")

    assert grammar.is_final(0) is False
    assert grammar.allowed_tokens(0, 8).tolist() == [
        False,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert grammar.allowed_tokens(1, 8).tolist() == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert grammar.allowed_tokens(2, 8).tolist() == [
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert grammar.is_final(3) is True


def test_grammar_state_advances_only_on_allowed_tokens():
    grammar = compile_grammar("1,2|3")

    assert grammar.advance(0, 1) == 1
    assert grammar.advance(0, 2) == 1

    with pytest.raises(ValueError):
        grammar.advance(0, 3)
    with pytest.raises(ValueError):
        grammar.advance(2, 3)


def test_grammar_allows_only_eos_in_the_final_state():
    grammar = TokenSequenceGrammar([{1}], eos_token_id=2)

    assert grammar.is_final(0) is False
    assert grammar.allowed_tokens(0, 5).tolist() == [False, True, False, False, False]
    assert grammar.is_final(1) is True
    assert grammar.allowed_tokens(1, 5).tolist() == [False, False, True, False, False]


def test_grammar_without_eos_has_an_empty_final_mask():
    grammar = TokenSequenceGrammar([{1}])

    assert grammar.is_final(1) is True
    assert not grammar.allowed_tokens(1, 5).any()


def test_grammar_mask_cache_is_reused_per_grammar_and_shape():
    grammar = TokenSequenceGrammar([{1, 2}])

    first = grammar.allowed_tokens(0, 8)
    second = grammar.allowed_tokens(0, 8)
    other_shape = grammar.allowed_tokens(0, 9)

    assert first is second
    assert first.shape == (8,)
    assert other_shape.shape == (9,)


def test_grammar_rejects_tokens_outside_the_vocabulary():
    grammar = TokenSequenceGrammar([{1, 9}])

    with pytest.raises(ValueError):
        grammar.allowed_tokens(0, 8)


def test_grammar_cache_compiles_each_grammar_once():
    cache = GrammarCache()

    first = cache.compile("1|2")
    second = cache.compile("1|2")
    other = cache.compile("3")

    assert first is second
    assert first is not other


@pytest.mark.parametrize("spec", ["", "   ", "|", "1|", "|2", "1,,2", "a", "-1", "1.5"])
def test_compile_grammar_rejects_invalid_specs(spec):
    with pytest.raises(ValueError):
        compile_grammar(spec)

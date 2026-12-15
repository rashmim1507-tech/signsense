from signsense.gloss_dictionary import display_gloss, english_to_gloss, render_tokens
from signsense.llm_translator import LLMTranslator, parse_gloss


def test_basic_sentence():
    assert english_to_gloss("Hello, my name is John") == ["HELLO", "MY", "NAME", "FS:JOHN"]


def test_wh_question_moves_to_end():
    assert english_to_gloss("What is your name?") == ["YOUR", "NAME", "WHAT"]
    assert english_to_gloss("How are you?") == ["YOU", "HOW"]


def test_time_word_moves_to_front():
    assert english_to_gloss("I am going to school tomorrow") == ["TOMORROW", "ME", "GO", "SCHOOL"]


def test_phrases_and_synonyms():
    assert english_to_gloss("Thanks! I love you") == ["THANK-YOU", "I-LOVE-YOU"]
    assert english_to_gloss("Nice to meet you") == ["NICE", "MEET", "YOU"]
    assert english_to_gloss("I don't understand") == ["ME", "NOT", "UNDERSTAND"]


def test_suffix_stripping():
    assert english_to_gloss("she likes eating") == ["HE-SHE", "LIKE", "EAT"]


def test_render_tokens():
    tokens = render_tokens(["HELLO", "FS:AMD"])
    assert tokens[0]["type"] == "sign" and tokens[0]["emoji"]
    assert tokens[1]["type"] == "fingerspell"
    assert [x["letter"] for x in tokens[1]["letters"]] == ["A", "M", "D"]
    assert display_gloss(["HELLO", "FS:AMD"]) == "HELLO fs-AMD"


def test_parse_llm_gloss():
    assert parse_gloss("YOUR NAME WHAT\nextra line") == ["YOUR", "NAME", "WHAT"]
    assert parse_gloss("ME fs-ANA HAPPY") == ["ME", "FS:ANA", "HAPPY"]
    assert parse_gloss("ME BANANA") == ["ME", "FS:BANANA"]


def test_llm_falls_back_to_dictionary_when_server_down():
    llm = LLMTranslator("http://127.0.0.1:9/v1", "test-model", timeout=0.5)
    gloss, engine = llm.translate("thank you")
    assert engine == "dictionary" and gloss == ["THANK-YOU"]


def test_reordering_is_per_sentence():
    assert english_to_gloss("What is your name? I am Sam.") == ["YOUR", "NAME", "WHAT", "ME", "FS:SAM"]

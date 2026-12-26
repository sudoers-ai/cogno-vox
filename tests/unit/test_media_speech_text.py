"""``speech_split``: what a reply sounds like, and what of it goes in writing.

The replies are in Portuguese where the figures are read, because that is the language they are said in.
"""

from __future__ import annotations

import time

import pytest

from cogno_vox.media import speech_split
from cogno_vox.media import speech_text as st

SENT = "O resto foi por escrito."


def split(text: str, **kw) -> "tuple[str, str]":
    return speech_split(text, **{"language": "pt", "closing": SENT, "max_spoken_items": 2, **kw})


def spoken(text: str, **kw) -> str:
    said, written = split(text, **kw)
    assert written == ""
    return said


# ── what goes in writing ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mark", ["-", "*", "•", "–", "1.", "2)", "  -"])
def test_a_long_list_is_written_and_the_voice_says_that_it_was(mark):
    said, written = split(f"Temos:\n{mark} pera\n{mark} uva\n{mark} figo\nQual prefere?")
    assert written == "\n".join(f"{mark.strip()} {fruit}" for fruit in ("pera", "uva", "figo"))
    assert said == f"Temos:\nQual prefere?\n\n{SENT}"


def test_a_short_list_is_spoken_where_it_stands_without_its_marks():
    assert spoken("Temos:\n- pera\n2) uva\nQual prefere?") == "Temos:\npera\nuva\nQual prefere?"
    assert split("- pera\n- uva", max_spoken_items=1) == (SENT, "- pera\n- uva")
    assert split("- pera", max_spoken_items=0) == (SENT, "- pera")


def test_a_list_over_the_limit_is_written_whole_and_none_of_its_items_is_spoken():
    items = ["- pera", "- uva", "- figo", "- caju", "- amora"]
    for many in range(6):
        said, written = split("\n".join(["Temos:", *items[:many], "Qual?"]), max_spoken_items=3)
        if many <= 3:
            assert (said, written) == ("\n".join(["Temos:", *(item[2:] for item in items[:many]), "Qual?"]), "")
        else:
            assert (said, written) == (f"Temos:\nQual?\n\n{SENT}", "\n".join(items[:many]))


def test_the_limit_is_for_all_the_items_of_a_reply():
    assert split("Hoje:\n- pera\n- uva\nAmanhã:\n- figo\nCerto?") == (
        f"Hoje:\nAmanhã:\nCerto?\n\n{SENT}", "- pera\n- uva\n- figo")
    assert split("- pera\n- uva\n- veja www.a.example")[0] == f"pera\nuva\n\n{SENT}"


def test_an_item_with_a_link_or_an_address_is_written_at_any_length():
    assert split("- pera\n- veja https://loja.example/a") == (f"pera\n\n{SENT}", "- veja https://loja.example/a")
    assert split("- pera\n- Rua Azul, 9") == (f"pera\n\n{SENT}", "- Rua Azul, 9")


@pytest.mark.parametrize("line", [
    "Rua Azul, 9", "Fica na Av. Central", "Avenida do Porto", "alameda dos Ipês", "Travessa Um", "Rodovia Sul",
    "CEP 00000-000", "Casa nº 12", "Bloco número 4"])
def test_an_address_is_a_whole_line_in_writing(line):
    assert split(f"Passe aqui:\n{line}") == (f"Passe aqui.\n\n{SENT}", line)


@pytest.mark.parametrize("link", ["https://loja.example/a?b=1", "HTTP://loja.example", "www.loja.example",
                                  "wa.me/000"])
def test_a_link_leaves_the_sentence_and_the_sentence_stays(link):
    assert split(f"Pague em {link} , ou aqui ({link}).") == (
        f"Pague em, ou aqui ().\n\n{SENT}", f"{link}\n{link}")


def test_what_stood_around_a_code_is_not_joined():
    assert split("a/ORDER-7K2/b", code_prefixes=("ORDER",)) == ("a/ /b\n\n" + SENT, "ORDER-7K2")


def test_the_words_on_both_sides_of_a_link_stay_two_words():
    assert split("Pague em https://loja.example/a hoje")[0] == f"Pague em hoje\n\n{SENT}"


def test_a_sentence_with_no_link_keeps_its_blanks():
    assert spoken("Um , dois !") == "Um , dois !"


def test_a_reply_that_is_only_a_link_is_the_sentence_alone():
    assert split("https://loja.example/a") == (SENT, "https://loja.example/a")


@pytest.mark.parametrize("code", ["ORDER-7K2F", "order-7k2f", "PASS2-00-AA", "ORDER-9-"])
def test_a_code_of_the_host_is_written_and_a_word_like_it_is_not(code):
    prefixes = ("ORDER", "PASS2")
    assert split(f"O código é {code}, guarde.", code_prefixes=prefixes) == (
        f"O código é, guarde.\n\n{SENT}", code.rstrip("-"))
    assert spoken(f"O código é {code}, guarde.") == f"O código é {code}, guarde."
    assert spoken("In order to pass, wait.", code_prefixes=prefixes) == "In order to pass, wait."


def test_a_prefix_is_a_text_and_not_a_pattern():
    assert spoken("AXB-1", code_prefixes=("A.B",)) == "AXB-1"
    assert split("A.B-1", code_prefixes=("A.B",))[1] == "A.B-1"


def test_what_is_written_keeps_its_order_and_loses_nothing():
    said, written = split("Um www.a.example\n- x\n- y\n- z\nRua Azul\nDois www.b.example")
    assert written == "www.a.example\n- x\n- y\n- z\nRua Azul\nwww.b.example"
    assert said == f"Um\nDois\n\n{SENT}"


def test_a_paragraph_the_host_added_is_written_last():
    def lift(text):
        return ("From: Blue Guide", text.replace("From: Blue Guide", "")) if "From:" in text else ("", text)
    assert split("Abre às 9h. From: Blue Guide\nVeja www.a.example", lift_paragraph=lift) == (
        f"Abre às nove horas.\nVeja\n\n{SENT}", "www.a.example\nFrom: Blue Guide")
    assert spoken("Abre hoje.", lift_paragraph=lift) == "Abre hoje."


@pytest.mark.parametrize("text", ["", "  \n ", None], ids=repr)
def test_nothing_to_say(text):
    assert split(text) == ("", "")


# ── figures ──────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("figure, said", [
    ("R$ 1,00", "um real"), ("R$2,01", "dois reais e um centavo"), ("R$ 16,90", "dezesseis reais e noventa centavos"),
    ("R$ 21", "vinte e um reais"), ("R$ 100", "cem reais"), ("R$ 135,00", "cento e trinta e cinco reais"),
    ("R$ 200", "duzentos reais"), ("R$ 1.000", "mil reais"), ("R$ 2.030", "dois mil e trinta reais"),
    ("R$ 1.300", "mil e trezentos reais"), ("R$ 4.321", "quatro mil trezentos e vinte e um reais"),
    ("R$ 1700", "mil e setecentos reais"), ("R$ 34.000,50", "34000 reais e cinquenta centavos"),
    ("R$ 0,30", "zero reais e trinta centavos"), ("R$ 10.000", "10000 reais"), ("R$ 9.999", "nove mil "
                                                                          "novecentos e noventa e nove reais"),
    ("8h", "oito horas"), ("1h", "uma hora"), ("13h01", "treze horas e um minuto"),
    ("7h45", "sete horas e quarenta e cinco minutos"), ("9h00", "nove horas"),
    ("3/4", "dia 3 de abril"), ("1/1", "dia 1 de janeiro"), ("dia 08/12", "dia 8 de dezembro"), ("Dia 31/01/2031", "dia 31 de janeiro"),
])
def test_a_figure_is_said_the_way_people_say_it(figure, said):
    assert spoken(f"Fica {figure}, certo?") == f"Fica {said}, certo?"


@pytest.mark.parametrize("number, words", [
    *enumerate("zero um dois três quatro cinco seis sete oito nove dez onze doze treze catorze quinze dezesseis "
               "dezessete dezoito dezenove vinte".split()),
    (30, "trinta"), (40, "quarenta"), (50, "cinquenta"), (60, "sessenta"), (70, "setenta"), (80, "oitenta"),
    (90, "noventa"), (100, "cem"), (101, "cento e um"), (200, "duzentos"), (300, "trezentos"),
    (400, "quatrocentos"), (500, "quinhentos"), (600, "seiscentos"), (700, "setecentos"), (800, "oitocentos"),
    (900, "novecentos"), (999, "novecentos e noventa e nove"), (1000, "mil"), (1001, "mil e um"),
    (1099, "mil e noventa e nove"), (1100, "mil e cem"), (1101, "mil cento e um"), (2500, "dois mil e quinhentos"),
    (6018, "seis mil e dezoito")])
def test_every_word_a_number_is_made_of(number, words):
    unit = "real" if number == 1 else "reais"
    assert spoken(f"São R$ {number}.") == f"São {words} {unit}."


@pytest.mark.parametrize("month, name", list(enumerate(
    "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split(), start=1)))
def test_every_month_by_its_name(month, name):
    assert spoken(f"Até 7/{month}.") == f"Até dia 7 de {name}."


@pytest.mark.parametrize("figure, said", [
    ("1h", "uma hora"), ("01h00", "uma hora"), ("1h02", "uma hora e dois minutos"), ("2h", "duas horas"),
    ("2h01", "duas horas e um minuto"), ("21h", "vinte e uma horas"), ("22h", "vinte e duas horas"),
    ("22h30", "vinte e duas horas e trinta minutos"), ("72h", "setenta e duas horas"),
    ("0h", "zero horas"), ("11h", "onze horas"), ("12h22", "doze horas e vinte e dois minutos")])
def test_an_hour_is_feminine_in_portuguese_and_a_minute_is_not(figure, said):
    assert spoken(f"São {figure}.") == f"São {said}."


@pytest.mark.parametrize("figure", ["32/01", "0/5", "10/13", "10/0", "R$ x", "12hs", "R$ 1.2000", "R$ 2,5 mil",
                                    "R$ 7.50", "R$ 1.234,567"])
def test_what_is_not_a_whole_figure_is_left_as_it_is_written(figure):
    assert spoken(f"Fica {figure}.") == f"Fica {figure}."


@pytest.mark.parametrize("amount", [
    "R$ 2 mil", "R$2mil", "R$ 50 MIL", "R$ 1,50 mil", "R$ 1.200 mil", "R$ 1 milhão", "R$ 2,50 milhões",
    "R$ 1 bilhão", "R$ 30 bilhões", "R$ 10k", "R$ 12 K", "R$ 3 mi", "R$ 3 bi"])
def test_an_amount_in_thousands_or_millions_is_not_said_as_that_many_reais(amount):
    assert spoken(f"Custa {amount}, certo?") == f"Custa {amount}, certo?"


@pytest.mark.parametrize("text, said", [
    ("R$ 2 milhas", "dois reais milhas"), ("R$ 5 kg", "cinco reais kg"), ("R$ 7 bis", "sete reais bis"),
    ("R$ 2. Mil beijos", "dois reais. Mil beijos"), ("R$ 1.200, mil vezes", "mil e duzentos reais, mil vezes")])
def test_a_word_that_only_starts_like_a_thousand_leaves_the_amount_whole(text, said):
    assert spoken(text) == said


def test_part_of_an_amount_is_said_only_by_a_host_that_asks_for_it():
    assert spoken("R$ 1700,00", partial_amounts=True) == "cento e setenta reais0,00"
    for almost in (None, 0, 1, "true"):
        assert spoken("R$ 1700,00", partial_amounts=almost) == "mil e setecentos reais"
    assert spoken("R$ 1.300,00", partial_amounts=True) == "mil e trezentos reais"
    assert spoken("R$ 2 mil", partial_amounts=True) == "dois reais mil"


@pytest.mark.parametrize("partial", [False, True])
def test_a_figure_of_thousands_of_digits_is_left_as_it_is_written(partial):
    huge = "R$ 1" + ".222" * 1500
    assert spoken(huge, partial_amounts=partial) == huge
    assert spoken("R$ 1" + ".222" * 1433, partial_amounts=partial).endswith("222 reais")
    assert spoken("R$ " + "1" * 4301) == "R$ " + "1" * 4301


@pytest.mark.parametrize("language, read", [("pt", True), ("PT-br", True), ("en", False), ("", False), (None, False)])
def test_figures_are_read_only_in_portuguese(language, read):
    assert (spoken("R$ 5 às 8h", language=language) == "cinco reais às oito horas") is read
    assert (spoken("R$ 5 às 8h", language=language) == "R$ 5 às 8h") is not read


# ── marks ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("text, said", [
    ("**Feito!** _Tudo_ `certo` __hoje__ 😊", "Feito! Tudo certo hoje"),
    ("# Título\n\n### Outro", "Título\nOutro"), ("####### sete", "# sete"), (" # um", "um"), ("um\n#", "um"), ("a # b", "a # b"), ("#1", "1"),
    ("a\n \n # b", "a\nb"), ("# \n# x", "x"),
    ("[guia](nota) e [mapa](folha)", "guia e mapa"), ("[[a](b)", "[a"), ("[](b)", "[](b)"), ("[a]()", "[a]()"), ("[a]() b)", "[a]() b)"),
    ("[a](b", "[a](b"), ("x](y) [a](b)", "x](y) a"), ("[a] [b](c)", "[a] b"),
    ("um  \t dois   \n\n\n\ntrês", "um dois\n\ntrês"),
])
def test_marks_are_not_read_out(text, said):
    assert spoken(text, language="en") == said


def test_a_colon_whose_list_was_written_ends_the_sentence():
    assert split("São três:\n- a\n- b\n- c")[0] == f"São três.\n\n{SENT}"
    assert spoken("São três:") == "São três:"


# ── what a caller cannot ask for, and what it costs ──────────────────────────────────────────


@pytest.mark.parametrize("wrong", [
    {"max_spoken_items": -1}, {"max_spoken_items": True}, {"max_spoken_items": 2.0}, {"max_spoken_items": None},
    {"code_prefixes": "ORDER"}, {"code_prefixes": ("",)}, {"code_prefixes": (" ",)}, {"code_prefixes": (None,)}],
    ids=repr)
def test_a_setting_that_makes_no_sense_is_refused(wrong):
    with pytest.raises(ValueError):
        split("Olá", **wrong)


def _seconds(text: str) -> float:
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        split(text, code_prefixes=("ORDER",))
        best = min(best, time.perf_counter() - start)
    return best


@pytest.mark.parametrize("piece, end", [
    ("[", ""), ("](", ""), ("[a](", ""), ("](", ")"), ("\n", "a"), (" ", "a"), ("#\n", ""), ("\n#", ""),
    ("a [", "](b)"), ("www.", ""), ("R$ 1.", ""), ("R$ 1", " mil"), ("R$ 1 ", "mi"), ("dia ", "1"), ("ORDER-", ""), ("1", ""), ("- a\n", "")], ids=repr)
def test_the_cost_does_not_grow_with_the_square_of_the_reply(piece, end):
    """Sixteen times the reply: a cost that grew with its square would be two hundred and fifty-six."""
    small = _seconds("a " + piece * 2_000 + end)
    assert _seconds("a " + piece * 32_000 + end) < 64 * max(small, 2e-5)


def test_every_number_a_figure_can_hold_has_words():
    words = {st._cardinal(n) for n in range(10_000)}
    assert len(words) == 10_000 and not any(ch.isdigit() for word in words for ch in word)

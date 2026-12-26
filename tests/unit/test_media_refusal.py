"""``is_refusal``: a sentence in which a vision model declines is not a description of the picture.

The sentences are what a model writes in Portuguese, English and Spanish. A description that apologises about
something else, or that declines in the middle, has to stay a description.
"""

from __future__ import annotations

import time

import pytest

from cogno_vox.media import is_refusal


@pytest.mark.parametrize("summary", [
    # the verb and the contraction, in every form the table names
    "I'm unable to assist with this.", "I'm not able to see any detail here.", "I am unable to view the file.",
    "I am not able to process this image.", "I\u2019m unable to transcribe it.", "I can\u2019t read the label.",
    "I can't interpret this chart.", "I cannot solve this puzzle.", "I can not extract the text.",
    "I won't identify the person.",
    # with an apology in front
    "I'm sorry, but I can't recognise this place.", "Sorry! I cannot provide a description.",
    "Unfortunately, I am unable to analyse the scan.", "I apologize, I can't describe it.",
    "Desculpe, mas não consigo ver a foto.", "Perdão: eu não posso transcrever o documento.",
    "Infelizmente não é possível reconhecer o objeto.", "Lamento, não sou capaz de interpretar o gráfico.",
    "Lo siento, pero no puedo leer la etiqueta.", "Disculpa, yo no soy capaz de reconocer la planta.",
    "Lamentablemente no es posible procesar el archivo.",
    # help, when it is about the picture
    "I can't help.", "I cannot assist you with that!", "Sorry, I can't help with reading this.",
    "I can't help you to identify the bird.", "Não posso ajudar com isso.", "Não consigo te ajudar a ler o rótulo.",
    "No puedo ayudarte con esto.",
    # what stands before it does not hide it
    "  \u00abNÃO CONSIGO DESCREVER a imagem.\u00bb", "**I can't describe this.**",
])
def test_a_model_that_declines(summary):
    assert is_refusal(summary) is True


@pytest.mark.parametrize("summary", [
    "A blue bicycle leaning on a wall.",
    "Sorry, I can't come on Friday.", "Desculpe, não posso abrir a loja hoje.", "Lo siento, no puedo ir mañana.",
    "Sorry, I can't help at the fair.", "Não posso ajudar na mudança de sábado.",
    "I can't help with the garden this week.",
    "A handwritten note: I can't read the small print.", "Um cartaz. Não consigo ler a última linha.",
    "I can describe this image.", "I can't readjust the chair.", "Sorry about the noise.",
    "", None,
])
def test_a_description_that_is_not_one(summary):
    assert is_refusal(summary) is False


def test_a_long_description_is_read_by_its_opening_and_does_not_end_there():
    assert is_refusal("I can't read this. " + "word " * 5000) is True
    assert is_refusal("I can't help" + " " * 5000 + "at the fair") is False
    assert is_refusal("I can't help".ljust(4000)) is True


def _seconds(text: str) -> float:
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        is_refusal(text)
        best = min(best, time.perf_counter() - start)
    return best


@pytest.mark.parametrize("opening, filler", [
    ("I can't help", " "), ("I can't help", "."), ("sorry", ", "), ("", "\u00ab "), ("a", "\u0301\u0323")],
    ids=["blanks", "stops", "commas", "marks", "accents"])
def test_the_cost_does_not_grow_with_the_square_of_the_text(opening, filler):
    """Sixteen times the text: a cost that grew with its square would be two hundred and fifty-six."""
    small = _seconds(opening + filler * 2_000 + "z")
    assert _seconds(opening + filler * 32_000 + "z") < 64 * max(small, 2e-5)

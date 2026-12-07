"""split_sentences: sentence-sized pieces for streaming synthesis."""

from __future__ import annotations

import pytest

from mytts.text_split import split_sentences


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("오늘은 날씨가 좋네요. 같이 산책하러 갈까요?", ["오늘은 날씨가 좋네요.", "같이 산책하러 갈까요?"]),
        ("Hello there. How are you? I am fine!", ["Hello there.", "How are you?", "I am fine!"]),
        ("Really?! That is amazing news.", ["Really?!", "That is amazing news."]),
        (
            "Let me think about it... Okay, I am ready now.",
            ["Let me think about it...", "Okay, I am ready now."],
        ),
        ("잠깐만 기다려 주세요… 이제 시작할게요.", ["잠깐만 기다려 주세요…", "이제 시작할게요."]),
        (
            "今天天气很好。我们去公园吧！你觉得怎么样？",
            ["今天天气很好。", "我们去公园吧！", "你觉得怎么样？"],
        ),
    ],
)
def test_splits_at_sentence_enders(text, expected):
    assert split_sentences(text) == expected


def test_hangul_right_after_a_period_starts_a_new_sentence():
    assert split_sentences("첫 번째 문장입니다.두 번째 문장입니다.") == [
        "첫 번째 문장입니다.",
        "두 번째 문장입니다.",
    ]


def test_closing_quote_stays_with_its_sentence():
    assert split_sentences('"I am happy." She said that quietly.') == [
        '"I am happy."',
        "She said that quietly.",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "The value of pi is 3.14 and the site is example.com today.",
        "속도를 1.5배로 올리고 www.example.co.kr 주소로 오세요.",
    ],
)
def test_decimals_and_domains_are_not_split(text):
    assert split_sentences(text) == [text]


def test_split_still_happens_after_a_decimal_or_domain():
    assert split_sentences("Version 2.0 is out. Visit example.com now!") == [
        "Version 2.0 is out.",
        "Visit example.com now!",
    ]


def test_short_pieces_are_merged_into_the_next_one():
    assert split_sentences("네. 알겠어요. 그럼 내일 다시 이야기해요.") == [
        "네. 알겠어요. 그럼 내일 다시 이야기해요."
    ]
    assert split_sentences("Hi. Ok. This is a longer sentence. And another one here.") == [
        "Hi. Ok. This is a longer sentence.",
        "And another one here.",
    ]


def test_trailing_short_piece_joins_the_previous_one():
    assert split_sentences("This is a complete sentence. Yes.") == ["This is a complete sentence. Yes."]


def test_trailing_short_piece_stays_separate_when_the_join_would_be_too_long():
    first = "A sentence that is exactly forty chars."
    assert split_sentences(f"{first} Yes.", max_chars=40) == [first, "Yes."]


def test_text_that_is_only_short_is_still_spoken():
    assert split_sentences("네.") == ["네."]


def test_min_chars_controls_merging():
    assert split_sentences("Hi. Ok. Go.", min_chars=1) == ["Hi.", "Ok.", "Go."]


def test_long_piece_is_cut_after_a_comma():
    head = "가나다라마바사아자차" * 6
    tail = "카타파하" * 15
    assert split_sentences(f"{head}, {tail}") == [f"{head},", tail]


def test_comma_is_preferred_over_a_later_space():
    head = "가" * 55
    tail = " ".join(["나"] * 30)
    assert split_sentences(f"{head}, {tail}") == [f"{head},", tail]


def test_fullwidth_comma_is_a_cut_point():
    head = "가" * 70
    assert split_sentences(f"{head}，{'나' * 50}") == [f"{head}，", "나" * 50]


def test_long_piece_without_commas_is_cut_at_spaces():
    words = ["가나다라"] * 30
    pieces = split_sentences(" ".join(words))
    assert len(pieces) == 2
    assert all(len(piece) <= 100 for piece in pieces)
    # No word was cut in half.
    assert [word for piece in pieces for word in piece.split()] == words


def test_piece_without_any_break_is_cut_hard():
    assert split_sentences("가" * 250) == ["가" * 100, "가" * 100, "가" * 50]


def test_custom_max_chars():
    pieces = split_sentences(" ".join(["단어"] * 40), max_chars=30)
    assert len(pieces) > 1
    assert all(len(piece) <= 30 for piece in pieces)


@pytest.mark.parametrize("text", ["😊👍🎉", "😊! 🎉!", "!!! ... ???", "— · —"])
def test_pieces_without_letters_or_digits_are_dropped(text):
    assert split_sentences(text) == []


def test_emoji_only_piece_that_cannot_be_merged_is_dropped():
    assert split_sentences("This is a sentence that fills it. 😊", max_chars=34) == [
        "This is a sentence that fills it."
    ]


def test_emoji_after_a_sentence_is_kept_with_it():
    assert split_sentences("오늘 방송 와주셔서 감사합니다! 😊") == ["오늘 방송 와주셔서 감사합니다! 😊"]


@pytest.mark.parametrize("text", ["", "   ", "\n\n", "\r\n \t "])
def test_empty_input(text):
    assert split_sentences(text) == []


def test_each_line_is_split_separately():
    assert split_sentences("First line here\nSecond line here") == ["First line here", "Second line here"]
    assert split_sentences("첫 번째 줄입니다\r\n두 번째 줄입니다\r세 번째 줄입니다") == [
        "첫 번째 줄입니다",
        "두 번째 줄입니다",
        "세 번째 줄입니다",
    ]


def test_whitespace_is_collapsed():
    assert split_sentences("Hello    there  \t   friend.") == ["Hello there friend."]


@pytest.mark.parametrize("max_chars", [20, 40, 100])
def test_pieces_keep_all_text_in_order_and_respect_max_chars(max_chars):
    text = (
        "안녕하세요, 여러분! 오늘은 정말 오랜만에 방송을 켰어요. 목이 아파서 한동안 쉬었거든요… "
        "그래도 이제는 이 프로그램 덕분에 다시 이야기할 수 있어요. 3.5초 정도 기다려 주세요. "
        "질문은 example.com 게시판에 남겨 주시면, 하나씩 천천히 읽어 볼게요!"
    )
    pieces = split_sentences(text, max_chars=max_chars)
    assert all(piece and piece == piece.strip() for piece in pieces)
    assert all(len(piece) <= max_chars for piece in pieces)
    # Cuts only happen at spaces, commas or sentence ends here, so re-joining restores the text.
    assert " ".join(pieces).replace(" ", "") == text.replace(" ", "")

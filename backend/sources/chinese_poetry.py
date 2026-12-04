"""chinese-poetry (JackeyGao and contributors): the Four Books and the Book of Odes in Chinese."""

import json
from urllib.parse import quote

from ..parsers.counts import counted, exact
from ..source import Edition

REPO = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/b8594f81a89752241442f2ce267d6f66f96704ee/"

EDITIONS = [
    Edition(
        "analects",
        "Analects",
        "Confucianism",
        "Four Books",
        "chinese-poetry, simplified script",
        "lzh",
        "Four Books",
        "Ancient text; collection MIT, JackeyGao.",
        REPO + "%E8%AE%BA%E8%AF%AD/lunyu.json",
    ),
    *(
        Edition(
            key,
            title,
            "Confucianism",
            family,
            "chinese-poetry, Chinese text",
            "lzh",
            family,
            "Ancient text. MIT, JackeyGao and contributors.",
            REPO + quote(path) + ".json",
        )
        for key, title, path, family in [
            ("daxue", "Great Learning", "四书五经/daxue", "Four Books"),
            ("zhongyong", "Doctrine of the Mean", "四书五经/zhongyong", "Four Books"),
            ("mengzi", "Mencius", "四书五经/mengzi", "Four Books"),
            ("shijing", "Book of Odes", "诗经/shijing", "Five Classics"),
        ]
    ),
]


def books(raw):
    data = json.loads(raw)
    return data if isinstance(data, list) else [data]


def units(edition, raw):
    if edition.id == "analects":
        for chapter, item in enumerate(json.loads(raw), 1):
            for i, paragraph in enumerate(item["paragraphs"], 1):
                yield item["chapter"], f"{chapter}.{i}", paragraph
        return
    for i, book in enumerate(books(raw), 1):
        if edition.id == "shijing":
            section = book["chapter"] + " · " + book["section"]
            for n, line in enumerate(book["content"], 1):
                yield section, f"{i}. {book['title']} {n}", line
        else:
            for n, line in enumerate(book["paragraphs"], 1):
                yield book["chapter"], f"{i}.{n}", line


def inventory(edition, raw, rows):
    if edition.id == "analects":
        return exact(
            edition,
            [
                (f"{b}.{p}", text)
                for b, book in enumerate(json.loads(raw), 1)
                for p, text in enumerate(book["paragraphs"], 1)
            ],
            rows,
        )
    return counted(
        edition,
        sum(len(b.get("content", b.get("paragraphs", []))) for b in books(raw)),
        rows,
    )

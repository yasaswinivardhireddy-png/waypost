"""Text preprocessing: turns the HTML of community posts into plain text."""

from __future__ import annotations

import html
import re

# Moderators used to paste this banner into a post when closing it. It gives away the duplicate that we train to find.
_BANNER = re.compile(r"<blockquote>\s*(<p>)?\s*<strong>\s*Possible Duplicates?:?\s*</strong>.*?</blockquote>", re.IGNORECASE | re.DOTALL)
_CODE = re.compile(r"</?code>", re.IGNORECASE)
_ITEM = re.compile(r"<li[^>]*>", re.IGNORECASE)
_INLINE = re.compile(r"</?(?:a|b|i|em|strong|span|sup|sub|kbd|s|del|strike|u|small|big)(?:\s[^>]*)?>", re.IGNORECASE)
_TAG = re.compile(r"<(?:!--.*?--|/?[a-zA-Z][^>]*)>", re.DOTALL)
_SPACE = re.compile(r"\s+")


def clean_html(body: str) -> str:
    """Plain text of a post: tags removed, code kept between backticks, whitespace collapsed.

    >>> clean_html("<p>Use <code>adb</code> &amp; <b>wait</b>.</p><ul><li>One</li></ul>")
    'Use `adb` & wait. * One'
    """
    body = _BANNER.sub(" ", body)
    body = _CODE.sub("`", body)
    body = _ITEM.sub(" * ", body)
    body = _INLINE.sub("", body)
    body = _TAG.sub(" ", body)
    return squeeze(html.unescape(body))


def squeeze(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


def title_key(title: str) -> str:
    """A form of the title for finding the same question in two datasets, whatever its case and punctuation."""
    return re.sub(r"[\W_]+", " ", title.lower()).strip()

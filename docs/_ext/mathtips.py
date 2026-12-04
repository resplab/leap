"""Resolve ``:ref:`` roles inside MathJax ``\\texttip`` notes.

Sphinx treats math as raw TeX, so roles written inside it are never processed. This extension
finds ``:ref:`label``` and ``:ref:`text <label>``` in math, resolves the label the same way
Sphinx does, and replaces the role with a ``[[text|url]]`` marker. ``_static/js/mathtips.js``
turns those markers into links when it builds the hover boxes.
"""

import re

from docutils import nodes
from sphinx.util import logging

logger = logging.getLogger(__name__)

REF_ROLE = re.compile(r":ref:`(?:([^`<]*?)\s*<([^`>]+)>|([^`]+))`")


def _resolve_refs(app, doctree, fromdocname):
    labels = app.env.domaindata["std"]["labels"]

    def replace(match, node):
        text, label = (match.group(1), match.group(2)) if match.group(2) else (None, match.group(3))
        label = label.strip().lower()
        if label not in labels:
            logger.warning("mathtips: undefined label %r in math", label, location=node)
            return text or label
        docname, anchor, title = labels[label]
        url = app.builder.get_relative_uri(fromdocname, docname)
        if anchor:
            url += "#" + anchor
        return f"[[{text or title}|{url}]]"

    for node in list(doctree.findall(lambda n: isinstance(n, (nodes.math, nodes.math_block)))):
        source = node.astext()
        if ":ref:`" not in source:
            continue
        new = REF_ROLE.sub(lambda m: replace(m, node), source)
        node.children = [nodes.Text(new)]
        if "latex" in node:
            node["latex"] = new


def setup(app):
    app.connect("doctree-resolved", _resolve_refs)
    return {"parallel_read_safe": True, "parallel_write_safe": True}

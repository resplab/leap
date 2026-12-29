"""Small additions for linking around math.

``:anchor:`label```
    An invisible link target, for spots RST can't otherwise label, such as a table cell that
    holds only math::

        * - :anchor:`p-lambda` :math:`p(\\lambda)`

    It also works inside ``.. math::`` blocks, where it marks that spot in the equation via
    MathJax's ``\\cssId``::

        :anchor:`phi-prev` \\log(\\phi_{\\text{prev}}) &= \\beta_0 + ...

    Link to it with ``:ref:`p(λ) <p-lambda>```. Like any target without a title, ``:ref:``
    needs the link text spelled out.

``:mref:`math <label>```
    Like ``:ref:``, but the link text is math::

        the target :mref:`\\phi_{\\text{prev}} <phi-prev>` from Model 1

    It also works inside ``.. math::`` blocks, where it becomes MathJax's ``\\href``::

        \\log(\\omega_{\\lambda}) = :mref:`\\log(\\omega_{\\text{fhx}}) <omega-fhx>` + ...

``:ref:`` inside MathJax ``\\texttip`` notes
    Sphinx treats math as raw TeX, so roles written inside it are never processed. This
    extension finds ``:ref:`label``` and ``:ref:`text <label>``` in math, resolves the label the
    same way Sphinx does, and replaces the role with a ``[[text|url]]`` marker.
    ``_static/js/mathtips.js`` turns those markers into links when it builds the hover boxes.
"""

import re

from docutils import nodes, utils
from sphinx.util import logging

logger = logging.getLogger(__name__)

MREF_ROLE = re.compile(r":mref:`([^`]*?)\s*<([^`<>]+)>`")
REF_ROLE = re.compile(r":ref:`(?:([^`<]*?)\s*<([^`>]+)>|([^`]+))`")
ANCHOR_ROLE = re.compile(r":anchor:`([^`]+)`")


def _register_anchor(env, text, location):
    label = text.strip().lower()
    node_id = nodes.make_id(label)
    anonlabels = env.domaindata["std"]["anonlabels"]
    if label in anonlabels and anonlabels[label] != (env.docname, node_id):
        logger.warning(
            "mathtips: duplicate label %r, other instance in %s",
            label, anonlabels[label][0], location=location,
        )
    anonlabels[label] = (env.docname, node_id)
    return node_id


def anchor_role(name, rawtext, text, lineno, inliner, options=None, content=None):
    env = inliner.document.settings.env
    node_id = _register_anchor(env, text, (env.docname, lineno))
    return [nodes.target("", "", ids=[node_id], classes=["anchor"])], []


def _math_nodes(doctree):
    return list(doctree.findall(lambda n: isinstance(n, (nodes.math, nodes.math_block))))


def _set_math(node, new):
    node.children = [nodes.Text(new)]
    if "latex" in node:
        node["latex"] = new


def _math_anchors(app, doctree):
    """Turn :anchor:`label` inside math into an (empty) element with that id."""
    for node in _math_nodes(doctree):
        source = node.astext()
        if ":anchor:`" not in source:
            continue

        def replace(match):
            node_id = _register_anchor(app.env, match.group(1), node)
            return r"\cssId{%s}{}" % node_id

        _set_math(node, ANCHOR_ROLE.sub(replace, source))


class mathref(nodes.Inline, nodes.Element):
    """Placeholder for :mref:, replaced by a link around the math once labels are known."""


def mref_role(name, rawtext, text, lineno, inliner, options=None, content=None):
    # as docutils' own :math: role does: get the TeX backslashes back
    source = utils.unescape(text, restore_backslashes=True)
    match = re.fullmatch(r"(.*?)\s*<([^<>]+)>", source, re.DOTALL)
    if not match:
        msg = inliner.reporter.error("mref needs the form :mref:`math <label>`", line=lineno)
        return [inliner.problematic(rawtext, rawtext, msg)], [msg]
    latex, label = match.group(1).strip(), match.group(2).strip().lower()
    return [mathref(rawtext, latex=latex, label=label)], []


def _lookup(app, label, fromdocname, node):
    """Return (url, title) for a label, the way :ref: would resolve it, or None."""
    std = app.env.domaindata["std"]
    if label in std["labels"]:
        docname, anchor, title = std["labels"][label]
    elif label in std["anonlabels"]:
        (docname, anchor), title = std["anonlabels"][label], label
    else:
        logger.warning("mathtips: undefined label %r", label, location=node)
        return None
    url = app.builder.get_relative_uri(fromdocname, docname)
    if anchor:
        url += "#" + anchor
    return url, title


def _resolve_refs(app, doctree, fromdocname):
    for node in list(doctree.findall(mathref)):
        math = nodes.math(node["latex"], node["latex"])
        found = _lookup(app, node["label"], fromdocname, node)
        if found:
            math = nodes.reference("", "", math, refuri=found[0], internal=True)
        node.replace_self(math)

    def replace(match, node):
        text, label = (match.group(1), match.group(2)) if match.group(2) else (None, match.group(3))
        found = _lookup(app, label.strip().lower(), fromdocname, node)
        if not found:
            return text or label
        return f"[[{text or found[1]}|{found[0]}]]"

    def replace_mref(match, node):
        latex, label = match.group(1).strip(), match.group(2).strip().lower()
        found = _lookup(app, label, fromdocname, node)
        if not found:
            return latex
        return r"\href{%s}{%s}" % (found[0], latex)

    for node in _math_nodes(doctree):
        source = node.astext()
        if ":mref:`" in source:
            source = MREF_ROLE.sub(lambda m: replace_mref(m, node), source)
            _set_math(node, source)
        if ":ref:`" not in source:
            continue
        _set_math(node, REF_ROLE.sub(lambda m: replace(m, node), source))


def setup(app):
    app.add_role("anchor", anchor_role)
    app.add_role("mref", mref_role)
    app.add_node(mathref)
    app.connect("doctree-read", _math_anchors)
    app.connect("doctree-resolved", _resolve_refs)
    return {"parallel_read_safe": True, "parallel_write_safe": True}

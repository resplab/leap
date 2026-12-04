# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html


import os
import sys
from pybtex.style.labels import BaseLabelStyle
from pybtex.style.formatting.unsrt import Style as UnsrtStyle
from pybtex.plugin import register_plugin
sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(0, os.path.abspath("_ext"))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'leap'
copyright = '2024, Tae Yoon (Harry) Lee, Ainsleigh Hill, Mark Ewert'
author = 'Tae Yoon (Harry) Lee, Ainsleigh Hill, Mark Ewert'
release = '1.0.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    # 'sphinx.ext.todo',
    'sphinx.ext.coverage',
    'sphinx.ext.mathjax',
    # "sphinx.ext.mathbase",
    'sphinx.ext.viewcode',
    'sphinx.ext.autodoc',
    'sphinx.ext.doctest',
    'sphinx.ext.napoleon',
    # 'sphinx.ext.graphviz'
    "sphinx_immaterial",
    "sphinxcontrib.bibtex",
    "nbsphinx",
    "myst_nb",
    "mathtips",  # _ext/mathtips.py: :ref: inside \texttip notes
    # "sphinx_immaterial.apidoc.python.apigen"
]

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
]

myst_dmath_double_inline = True
myst_dmath_allow_space = True
nbsphinx_execute = "always"
nbsphinx_requirejs_path = ""
# object_description_options = []
# object_description_options.append(("py:.*", dict(wrap_signatures_with_css=True)))


templates_path = ["_templates"]
exclude_patterns = ["_build", "build", ".DS_Store", "model/model-antibiotics.ipynb"]
suppress_warnings = ["myst.header"]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_immaterial"
html_title = ""
html_logo = "_static/img/logo.png" 

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".

html_static_path = ['_static']

html_css_files = [
    'css/custom.css'
]

html_js_files = [
    'js/mathtips.js'
]

bibtex_bibfiles = ["_static/bibliography.bib"]

html_theme_options = {
    "icon": {
        "repo": "fontawesome/brands/github",
        "edit": "material/file-edit-outline",
    },
    "site_url": "",
    "repo_url": "https://github.com/resplab/leap/",
    "repo_name": "LEAP",
    "edit_uri": "blob/main/docs",
    "globaltoc_collapse": True,
    "features": [
        "navigation.expand",
        # "navigation.tabs",
        # "toc.integrate",
        "navigation.sections",
        # "navigation.instant",
        # "header.autohide",
        "navigation.top",
        # "navigation.tracking",
        # "search.highlight",
        "search.share",
        "toc.follow",
        "toc.sticky",
        "content.tabs.link",
        "announce.dismiss",
        "content.code.annotate"
    ],
    "palette": [
        {"primary": "blue"}
    ],
    "font": False,
    "version_dropdown": False,
    "toc_title_is_page_title": True,
    "social": [
        {
            "icon": "fontawesome/brands/github",
            "link": "https://github.com/resplab/leap/",
            "name": "Source on github.com",
        }
    ]
}

# Custom admonitions: provides `.. theorem::`, `.. lemma::`, and `.. proof::` directives
sphinx_immaterial_custom_admonitions = [
    {
        "name": "theorem",
        "title": "Theorem",
        "icon": "material/sigma",
        "color": (103, 58, 183),
    },
    {
        "name": "lemma",
        "title": "Lemma",
        "icon": "material/sigma",
        "color": (63, 81, 181),
    },
    {
        "name": "proof",
        "title": "Proof",
        "icon": "material/pencil-outline",
        "color": (96, 125, 139),
    },
]


# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = True
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True


autodoc_default_options = {
    'members': True,
    'member-order': 'bysource',
    'undoc-members': True,
    'exclude-members': '__weakref__'
}

autodoc_typehints_format = "fully-qualified"

latex_elements = {
    "preamble": r"""
    \usepackage{cancel}
    \usepackage{xcolor}
    """
}

# Custom Citation Style for Pybtex

class AuthorYearStyle(BaseLabelStyle):
    """Custom style: [AuthorYear] style."""

    def format_label(self, entry):
        author = "Anon"
        if entry.persons.get("author"):
            person = entry.persons["author"][0]
            if person.last_names:
                author = person.last_names[0]
        year = entry.fields.get("year", "n.d.")
        return f"{author}, {year}"

    def format_labels(self, sorted_entries):
        labels = [self.format_label(entry) for entry in sorted_entries]
        from collections import Counter
        counts = Counter(labels)
        seen = {}
        result = []
        for label in labels:
            if counts[label] > 1:
                idx = seen.get(label, 0)
                seen[label] = idx + 1
                result.append(f"{label}{chr(ord('a') + idx)}")
            else:
                result.append(label)
        return result

class AuthorYear(UnsrtStyle):
    default_label_style = "authoryearlabel"


register_plugin("pybtex.style.labels", "authoryearlabel", AuthorYearStyle)
register_plugin("pybtex.style.formatting", "authoryear", AuthorYear)


# MathJax

mathjax3_config = {
    "tex": {
        "macros": {
            "undernote": [r"\textcolor{#1}{\underbrace{#2}_{#3}}", 3],
        }
    }
}

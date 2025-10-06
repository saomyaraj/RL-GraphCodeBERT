# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Parser loader that works with tree-sitter-languages package.
This provides pre-built parsers without needing to build them manually.
"""

from tree_sitter import Parser
try:
    from tree_sitter_languages import get_parser, get_language
    USE_TREE_SITTER_LANGUAGES = True
except ImportError:
    USE_TREE_SITTER_LANGUAGES = False
    print("⚠️  tree-sitter-languages not found. Install with: pip install tree-sitter-languages")


def get_language_parser(language_name):
    """
    Get a parser for the specified language.
    
    Args:
        language_name: 'python', 'java', 'javascript', 'go', 'php', 'ruby', 'c_sharp'
    
    Returns:
        Tuple of (Parser, Language)
    """
    if USE_TREE_SITTER_LANGUAGES:
        # Use pre-built parsers
        parser = get_parser(language_name)
        language = get_language(language_name)
        return parser, language
    else:
        # Fallback: try to use manually built library
        import os
        from tree_sitter import Language
        
        dfg_dir = os.path.dirname(os.path.abspath(__file__))
        lib_path = os.path.join(dfg_dir, 'my-languages.so')
        
        if not os.path.exists(lib_path):
            raise FileNotFoundError(
                f"Parser library not found at {lib_path}. "
                f"Please install tree-sitter-languages: pip install tree-sitter-languages"
            )
        
        parser = Parser()
        language = Language(lib_path, language_name)
        parser.set_language(language)
        return parser, language


# Pre-load common parsers
_parsers_cache = {}

def get_parser_for_language(lang):
    """Get cached parser for language."""
    if lang not in _parsers_cache:
        parser, language = get_language_parser(lang)
        _parsers_cache[lang] = (parser, language)
    return _parsers_cache[lang]

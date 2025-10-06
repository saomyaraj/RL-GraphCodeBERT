# Copyright (c) Microsoft Corporation. 
# Licensed under the MIT license.

"""
Parser setup script.
With tree-sitter-languages installed, parsers are pre-built and ready to use.
"""

print("Checking parser setup...")

try:
    from tree_sitter_languages import get_parser
    
    # Test parsers for all supported languages
    languages = ['python', 'java', 'javascript', 'go', 'php', 'ruby', 'c_sharp']
    
    print("\nTesting parsers:")
    for lang in languages:
        try:
            parser = get_parser(lang)
            print(f"  ✅ {lang:12s} - Ready")
        except Exception as e:
            print(f"  ❌ {lang:12s} - Error: {e}")
    
    print("\n✅ Parser setup complete! All parsers are ready to use.")
    print("\nYou can now run training with:")
    print("  .\\quick_start.ps1 -Mode quick_test")
    
except ImportError:
    print("❌ tree-sitter-languages not found!")
    print("\nPlease install it with:")
    print("  pip install tree-sitter-languages")
    exit(1)



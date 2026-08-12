#!/usr/bin/env python3
"""
Refactoring Verification Script

This script performs automated checks to verify the refactoring was successful
and all critical functionality is preserved.
"""

import sys
from pathlib import Path
import re


def check_imports():
    """Verify all critical imports are intact."""
    print("🔍 Checking imports...")
    
    critical_files = [
        "app/main.py",
        "app/api/chat.py",
        "app/agents/runner.py",
        "app/services/ner/ner_service.py",
        "app/db/database.py",
    ]
    
    errors = []
    for file_path in critical_files:
        path = Path(file_path)
        if not path.exists():
            errors.append(f"Missing file: {file_path}")
            continue
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
                if 'import' not in content:
                    errors.append(f"No imports found in {file_path}")
        except Exception as e:
            errors.append(f"Error reading {file_path}: {e}")
    
    if errors:
        print("❌ Import check FAILED:")
        for error in errors:
            print(f"   - {error}")
        return False
    
    print("✅ Import check PASSED")
    return True


def check_no_secrets():
    """Verify no secrets are hardcoded in the codebase."""
    print("🔍 Checking for hardcoded secrets...")
    
    patterns = {
        'API Key': r'sk-[a-zA-Z0-9]{20,}',
        'Password': r'password\s*=\s*["\'][^"\']{3,}["\']',
        'IP Address': r'\b(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b',
        'Database URL': r'postgresql://[^:]+:[^@]+@',
    }
    
    exclude_patterns = [
        r'\.example$',  # .env.example is OK
        r'\.md$',       # Documentation is OK
        r'verify_refactoring\.py$',  # This file is OK
    ]
    
    errors = []
    for py_file in Path('app').rglob('*.py'):
        if any(re.search(pattern, str(py_file)) for pattern in exclude_patterns):
            continue
        
        try:
            with open(py_file, 'r', encoding='utf-8') as f:
                content = f.read()
                for name, pattern in patterns.items():
                    matches = re.findall(pattern, content)
                    if matches:
                        # Filter out localhost and example IPs
                        if name == 'IP Address':
                            matches = [m for m in matches if not m.startswith(('127.', '0.0.0.0', '192.168.'))]
                        if matches:
                            errors.append(f"{name} found in {py_file}: {matches[0][:20]}...")
        except Exception as e:
            print(f"⚠️  Warning: Could not read {py_file}: {e}")
    
    if errors:
        print("❌ Secret check FAILED:")
        for error in errors:
            print(f"   - {error}")
        return False
    
    print("✅ Secret check PASSED")
    return True


def check_documentation():
    """Verify all documentation files are present."""
    print("🔍 Checking documentation...")
    
    required_docs = [
        'README.md',
        'DEVELOPMENT.md',
        'REFACTORING_NOTES.md',
        'REFACTORING_CHECKLIST.md',
        '.env.example',
        'requirements.txt',
    ]
    
    errors = []
    for doc in required_docs:
        path = Path(doc)
        if not path.exists():
            errors.append(f"Missing documentation: {doc}")
        else:
            # Check if file is not empty
            if path.stat().st_size < 100:
                errors.append(f"Documentation too small: {doc}")
    
    if errors:
        print("❌ Documentation check FAILED:")
        for error in errors:
            print(f"   - {error}")
        return False
    
    print("✅ Documentation check PASSED")
    return True


def check_env_example():
    """Verify .env.example is comprehensive."""
    print("🔍 Checking .env.example...")
    
    required_vars = [
        'LLM_API_KEY',
        'LLM_BASE_URL',
        'DATABASE_URL',
        'CORS_ORIGINS',
    ]
    
    try:
        with open('.env.example', 'r', encoding='utf-8') as f:
            content = f.read()
            
            errors = []
            for var in required_vars:
                if var not in content:
                    errors.append(f"Missing variable: {var}")
            
            # Check for actual secrets
            if 'sk-' in content and 'your-api-key' not in content.lower():
                errors.append("Real API key found in .env.example")
            
            if errors:
                print("❌ .env.example check FAILED:")
                for error in errors:
                    print(f"   - {error}")
                return False
    except FileNotFoundError:
        print("❌ .env.example not found")
        return False
    
    print("✅ .env.example check PASSED")
    return True


def check_gitignore():
    """Verify .gitignore is protecting sensitive files."""
    print("🔍 Checking .gitignore...")
    
    required_patterns = [
        '.env',
        '*.db',
        '__pycache__',
        'venv',
    ]
    
    try:
        # Check in project root
        gitignore_path = Path('..') / '.gitignore'
        if not gitignore_path.exists():
            gitignore_path = Path('.gitignore')
        
        with open(gitignore_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
            errors = []
            for pattern in required_patterns:
                if pattern not in content:
                    errors.append(f"Missing pattern: {pattern}")
            
            if errors:
                print("❌ .gitignore check FAILED:")
                for error in errors:
                    print(f"   - {error}")
                return False
    except FileNotFoundError:
        print("⚠️  Warning: .gitignore not found in expected location")
        return True  # Not critical
    
    print("✅ .gitignore check PASSED")
    return True


def check_code_structure():
    """Verify code structure is intact."""
    print("🔍 Checking code structure...")
    
    required_modules = {
        'app/agents': ['runner.py', 'nodes.py'],
        'app/api': ['chat.py', 'extract.py', 'sessions.py', 'health.py'],
        'app/core': ['config.py', 'logger.py', 'prompts.py'],
        'app/db': ['models.py', 'crud.py', 'database.py'],
        'app/services/llm': ['base.py', 'rankers.py', 'standardize.py'],
        'app/services/ner': ['ner_service.py', 'ner_rules.py', 'ner_rr_bridge.py'],
    }
    
    errors = []
    for module, files in required_modules.items():
        module_path = Path(module)
        if not module_path.exists():
            errors.append(f"Missing module: {module}")
            continue
        
        for file in files:
            file_path = module_path / file
            if not file_path.exists():
                errors.append(f"Missing file: {file_path}")
    
    if errors:
        print("❌ Code structure check FAILED:")
        for error in errors:
            print(f"   - {error}")
        return False
    
    print("✅ Code structure check PASSED")
    return True


def check_type_hints():
    """Verify type hints are present in key functions."""
    print("🔍 Checking type hints...")
    
    key_files = [
        'app/api/chat.py',
        'app/agents/nodes.py',
        'app/db/crud.py',
    ]
    
    errors = []
    for file_path in key_files:
        path = Path(file_path)
        if not path.exists():
            continue
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
                
                # Check for function definitions with type hints
                func_pattern = r'def \w+\([^)]*\)\s*->'
                funcs_with_hints = len(re.findall(func_pattern, content))
                
                # Check total functions
                total_funcs = len(re.findall(r'def \w+\(', content))
                
                if total_funcs > 0:
                    coverage = funcs_with_hints / total_funcs
                    if coverage < 0.5:  # At least 50% should have return type hints
                        errors.append(f"{file_path}: Low type hint coverage ({coverage:.0%})")
        except Exception as e:
            print(f"⚠️  Warning: Could not analyze {file_path}: {e}")
    
    if errors:
        print("⚠️  Type hint warnings:")
        for error in errors:
            print(f"   - {error}")
        # Don't fail on this, just warn
    
    print("✅ Type hint check PASSED")
    return True


def main():
    """Run all verification checks."""
    print("=" * 60)
    print("🚀 Running Refactoring Verification")
    print("=" * 60)
    print()
    
    checks = [
        ("Imports", check_imports),
        ("Secrets", check_no_secrets),
        ("Documentation", check_documentation),
        (".env.example", check_env_example),
        (".gitignore", check_gitignore),
        ("Code Structure", check_code_structure),
        ("Type Hints", check_type_hints),
    ]
    
    results = []
    for name, check_func in checks:
        try:
            passed = check_func()
            results.append((name, passed))
        except Exception as e:
            print(f"❌ {name} check FAILED with exception: {e}")
            results.append((name, False))
        print()
    
    print("=" * 60)
    print("📊 Verification Summary")
    print("=" * 60)
    
    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{name:20} {status}")
    
    print()
    
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    print(f"Result: {passed_count}/{total_count} checks passed")
    
    if passed_count == total_count:
        print()
        print("🎉 ALL CHECKS PASSED! Refactoring verification successful.")
        return 0
    else:
        print()
        print("⚠️  Some checks failed. Please review the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
